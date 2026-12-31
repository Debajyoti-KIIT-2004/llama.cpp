# CIPHER System Architecture

CIPHER is structured as a strict 7-layer C++20 pipeline designed for modularity, deterministic reproducibility, and low-overhead CPU execution.

## Architectural Overview

```text
+-------------------------------------------------------------------+
| Layer 7: Evaluation & Benchmarking (benchmark.hpp / .cpp)         |
|   5 Methods | ECE, Brier, AUROC, AURC, Risk@Cov | Bootstrap CIs   |
|   Ablations A–G | Peak RSS & P50/P95 Latency | CSV/JSON/JSONL     |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 6: Adaptive Sampling Controller (adaptive_controller)       |
|   Initial Pass -> Uncertainty Check -> Dynamic Extra Sampling     |
|   Hard Call & Token Budgets -> Selective Accept / Abstain         |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 5: Reliability Estimation (reliability.hpp / .cpp)          |
|   Logistic Regression (L2 + Val Selection) | Isotonic (PAVA)      |
|   Feature Normalisation | Missing-Value Masking | Persistence     |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 4: Uncertainty Feature Extraction (uncertainty.hpp / .cpp)  |
|   Token Entropy | Verbalised Confidence | Semantic Disagreement   |
|   Distribution-Shift Indicators (OOD Proxies)                     |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 3: Inference Backend (inference.hpp / .cpp)                 |
|   IInferenceBackend Interface                                     |
|   ├── LlamaCppBackend  (GGUF CPU inference + token probs)         |
|   ├── ReplayBackend    (Deterministic JSONL trace replay)         |
|   └── MockStochasticBackend (Offline pipeline dry-run only)       |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 2: Dataset Management (dataset.hpp / .cpp)                  |
|   JSONL Loader | Schema Validation | Duplicate & Hash Tracking    |
|   Group-Aware Reproducible Splits (Paraphrase Leakage Prevention) |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 1: Configuration & Serialization (config.hpp, json.hpp)     |
|   Zero-Dependency JSON Parser | Typed Config | Snapshot Export    |
+-------------------------------------------------------------------+
```

## Layer-by-Layer Design

### Layer 1: Configuration & Serialization (`json.hpp`, `config.hpp/.cpp`)
- Implements a self-contained RFC-8259-compliant JSON value tree (`cipher::Json`) supporting parsing, typed accessors, and deterministic serialization without external header dependencies.
- `ExperimentConfig` centralises inference parameters (backend, model path, context length, temperature, max tokens, seed), dataset paths and split ratios, feature flags, calibration method, adaptive controller thresholds/budgets, and output paths.
- Every run exports `experiment_config_snapshot.json` before evaluation completes.

### Layer 2: Dataset Management (`dataset.hpp/.cpp`)
- Loads structured JSONL records containing `id`, `domain`, `question`, `reference_answer`, `split`, `shift_type`, and optional `paraphrase_group_id`.
- Validates required fields, rejects duplicates, logs malformed lines explicitly, and computes a deterministic 64-bit FNV-1a content hash over the validated dataset.
- **Paraphrase Leakage Prevention**: When generating or verifying train/calibration/validation/test splits, all items sharing a `paraphrase_group_id` are assigned atomically to the same partition so paraphrased variants never span calibration and test sets.

### Layer 3: Inference Backend (`inference.hpp/.cpp`)
- Abstracted behind `IInferenceBackend` returning an `InferenceResult` struct containing generated text, token count, latency in milliseconds, per-token top-$k$ probability distributions (when exposed), and an `is_simulated` flag.
- **LlamaCppBackend** (`#ifdef CIPHER_ENABLE_LLAMACPP`): Wraps the `llama.cpp` C API (`llama_model_load_from_file`, `llama_init_from_model`, `llama_decode`), applies temperature sampling with explicit seed control, and extracts softmax probabilities over vocabulary logits at each generated token position.
- **ReplayBackend**: Reads pre-recorded JSONL inference traces keyed by `(sample_id, call_index)` for fast, exact offline iteration on calibration and controller policies.
- **MockStochasticBackend**: Deterministic seeded simulator for CI/CD, unit testing, and CPU dry-run validation. Always sets `is_simulated = true`.

### Layer 4: Uncertainty Feature Extraction (`uncertainty.hpp/.cpp`)
- Each signal is extracted independently and stored with explicit `std::optional<double>` / validity flags so missing features never silently default to `0.0`.
- **Token Entropy**: Computes $H(X_t) = -\sum_{v} p_t(v) \log p_t(v)$ per valid token position, recording mean entropy, max entropy, and valid token count.
- **Verbalised Confidence**: Prompts for a structured numeric confidence score in $[0, 1]$ or $[0, 100]$, parses and validates the range, and increments explicit parse-failure counters on malformed outputs.
- **Semantic Disagreement**: Normalises candidate responses, computes dense bag-of-n-gram / hash-projected or external embedding vectors, evaluates pairwise cosine similarity against a configured threshold, and aggregates semantic disagreement and majority-cluster consensus.
- **Distribution-Shift Indicators**: Extracts question character length, token count, type-token vocabulary ratio, structural complexity (punctuation/digit/operator density), and cosine distance to the calibration set centroid.

### Layer 5: Reliability Estimation (`reliability.hpp/.cpp`)
- Fits $P(\text{correct} \mid \mathbf{x})$ strictly on `calibration` (and optionally `validation`) partitions.
- **Zero Test-Set Leakage Guard**: `fit()` inspects every training record's `split` field and immediately throws `std::invalid_argument` if any record is labeled `"test"`.
- Supports:
  - **Logistic Regression**: Standardised features with missing-value imputation indicators, gradient descent with L2 regularisation selected via validation log-loss.
  - **Isotonic Regression**: Pool Adjacent Violators Algorithm (PAVA) guaranteeing monotonic calibrated probabilities.
  - **Single-Signal Calibration & Simple Multi-Signal Averaging**: Baseline estimators for ablation comparisons.
- Models serialize cleanly to JSON (`reliability_model.json`) with weights, normalisation means/stds, and metadata.

### Layer 6: Adaptive Sampling Controller (`adaptive_controller.hpp/.cpp`)
- Executes a two-stage (or iterative) compute-adaptive policy:
  1. Generates an initial sample ($k = 1$) and computes initial uncertainty features and reliability estimate $\hat{p}_1$.
  2. If $\hat{p}_1 \ge \tau_{\text{high}}$ (high confidence) or $\hat{p}_1 \le \tau_{\text{low}}$ (clearly unreliable), stops immediately—saving inference compute.
  3. If $\tau_{\text{low}} < \hat{p}_1 < \tau_{\text{high}}$ (uncertain band), dynamically allocates additional samples up to `max_calls` and `max_tokens_per_query`, updating semantic disagreement and reliability after each step.
  4. Applies the selective prediction threshold $\tau_{\text{abstain}}$ to output `ACCEPT` or `ABSTAIN`.
- Logs every decision step (trigger reason, running token count, call count, updated reliability) for post-hoc cost-performance analysis.

### Layer 7: Evaluation & Benchmarking (`benchmark.hpp/.cpp`)
- Evaluates all 5 methods on the exact same test sample IDs.
- Computes accuracy, coverage, selective risk, ECE (10-bin adaptive/uniform), Brier score, AUROC, AURC, Risk@Coverage (e.g., 50%, 70%, 90%), average calls/tokens, P50/P95 latency, peak RSS (`getrusage` on Linux), and stratified bootstrap 95% confidence intervals.
- Executes Ablations A–G by toggling individual feature families, calibration stages, and adaptive stopping rules via `ExperimentConfig`.
