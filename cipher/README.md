# CIPHER

**Compute-Adaptive Uncertainty Estimation for Small Language Models under Distribution Shift**

CIPHER is a modular C++20 research framework designed for CPU-only systems to investigate whether compute-adaptive uncertainty estimation can improve prediction reliability and inference efficiency in quantised small language models (SLMs) under controlled distribution shifts.

## Core Capabilities

- **7-Layer C++20 Architecture**: Configuration, Dataset Management, Inference (`llama.cpp` GGUF + Replay + Mock Dry-Run), Uncertainty Feature Extraction, Reliability Estimation, Adaptive Sampling Controller, and Evaluation & Benchmarking.
- **Zero-Dependency Offline Build**: Compiles out-of-the-box with `g++` (C++20) and `make` using a bundled JSON parser and test runner, while supporting full `CMake` integration with `llama.cpp` (`-DCIPHER_ENABLE_LLAMACPP=ON`) and `GoogleTest` (`-DCIPHER_USE_GTEST=ON`).
- **Four Uncertainty Signal Families**:
  - Token-level predictive entropy ($H(X) = -\sum p(x)\log p(x)$, mean and max aggregation).
  - Verbalised confidence parsing with strict range validation and failure tracking.
  - Multi-sample semantic disagreement via embedding cosine similarity.
  - Distribution-shift indicators (length, token count, vocabulary statistics, embedding distance, structural complexity).
- **Calibrated Reliability Estimation**: Logistic regression with L2 regularisation selection on validation data, isotonic regression (PAVA), single-signal calibration, and simple averaging—with strict runtime enforcement against test-set leakage.
- **Compute-Adaptive Sampling & Selective Prediction**: Dynamically allocates additional inference samples only when initial reliability is uncertain, respecting hard per-query call and token budgets, then decides to accept or abstain.
- **Reproducible Benchmarking & Ablations**: Evaluates all five comparative methods (`verbalised_confidence`, `token_entropy`, `fixed_self_consistency`, `static_multi_signal`, `adaptive_multi_signal`), computes ECE, Brier score, AUROC, AURC, Risk@Coverage, latency percentiles (P50/P95), peak RSS, bootstrap confidence intervals, and runs Ablations A–G.

## Repository Structure

```text
cipher/
├── CMakeLists.txt                     # Portable CMake build (Ubuntu Linux & Windows 11/WSL2)
├── Makefile                           # Zero-dependency offline C++20 build & test runner
├── README.md                          # Project overview and usage instructions
├── configs/
│   └── default_experiment.json        # Experiment, budget, calibration, and shift settings
├── include/cipher/                    # Public C++20 headers (Layers 1–7 + JSON)
├── src/                               # Implementation and CLI entrypoint
├── tests/                             # Unit and scientific validation tests (10 tests)
├── scripts/
│   ├── prepare_datasets.py            # Generates/prepares GSM8K, TruthfulQA, MBPP + shift splits
│   ├── verify_metrics.py              # Independent scikit-learn/numpy metric verification
│   └── plot_results.py                # Matplotlib publication figure generator
├── data/                              # Sample JSONL datasets with shift & paraphrase group labels
├── docs/
│   ├── ARCHITECTURE.md                # Detailed 7-layer system architecture
│   └── METHODOLOGY.md                 # Research questions, hypotheses, metrics, and ablations
├── paper/
│   └── cipher_manuscript.tex          # LaTeX research manuscript template
└── results/                           # Verified mock dry-run outputs and figures
```

## Quick Start (Offline Build & Dry Run)

### 1. Build and Run Tests (`make`)

```bash
make all
make test
```

All 10 unit and scientific validation tests (entropy math, verbalised confidence parsing, semantic disagreement, isotonic monotonicity, metric accuracy, budget enforcement, zero test-set leakage, paraphrase split isolation, and deterministic reproducibility) will execute.

### 2. Validate Datasets & Run End-to-End Dry-Run Benchmark

```bash
# Validate a JSONL dataset and inspect its content hash
./build/cipher validate-dataset --input data/gsm8k_sample.jsonl

# Run the 5-method benchmark suite (uses mock_stochastic backend by default)
./build/cipher benchmark --config configs/default_experiment.json

# Run the full Ablations A–G suite
./build/cipher ablate --config configs/default_experiment.json
```

> **Scientific Integrity Notice**: The default configuration uses `"backend": "mock_stochastic"` so the entire pipeline can be built, tested, and verified on CPU-only environments without GGUF weights. All outputs from this mode are explicitly tagged `"is_simulated": true` and must **never** be reported as empirical LLM findings.

### 3. Verify Metrics & Generate Figures (Python)

```bash
python3 scripts/verify_metrics.py --results results/benchmark_results.json --logs results/experiment_logs.jsonl
python3 scripts/plot_results.py --results results/benchmark_results.json --ablations results/ablation_results.json --output results/figures
```

## Building with `llama.cpp` for Real GGUF Experiments

To run empirical experiments with local quantised GGUF models (e.g., Qwen2.5-1.5B/3B, Llama-3.2-1B/3B, Phi-3-mini in `Q4_K_M` or `Q8_0`):

```bash
# 1. Clone and build llama.cpp (or point LLAMACPP_DIR to an existing checkout)
git clone https://github.com/ggml-org/llama.cpp.git external/llama.cpp

# 2. Configure and build CIPHER with llama.cpp enabled
cmake -B build -DCIPHER_ENABLE_LLAMACPP=ON -DLLAMACPP_DIR=external/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 3. Update configs/default_experiment.json:
#    Set "inference.backend" to "llamacpp"
#    Set "inference.model_path" to "/path/to/your-model.gguf"
#    Point "dataset.paths" to your full GSM8K / TruthfulQA / MBPP JSONL files

# 4. Execute benchmark and ablations
./build/cipher benchmark --config configs/default_experiment.json
./build/cipher ablate --config configs/default_experiment.json
```

To use the `replay` backend (replaying recorded real LLM traces stored as JSONL for fast deterministic calibration/controller iteration), set `"inference.backend": "replay"` and specify `"inference.replay_path"`.

## CLI Reference

| Command | Description |
| :--- | :--- |
| `cipher validate-dataset --input <path>` | Validates JSONL schema, checks duplicates/missing fields, and prints SHA-like content hash. |
| `cipher benchmark --config <path>` | Runs all 5 methods on identical evaluation samples, exports CSV/JSON/JSONL logs, model weights, and config snapshot. |
| `cipher ablate --config <path>` | Runs Full CIPHER plus Ablations A–G and exports `ablation_results.json`. |
| `cipher infer --config <path> --question "<text>"` | Runs single-query adaptive inference and prints extracted features, samples, reliability, and decision. |

## Reproducibility

Every benchmark run automatically writes:
1. `results/experiment_config_snapshot.json` — exact resolved parameters and random seed.
2. `results/reliability_model.json` — fitted calibration weights, feature normalisation stats, and split metadata.
3. `results/experiment_logs.jsonl` — per-sample step-by-step adaptive decisions, signals, token counts, and latencies.
4. `results/benchmark_results.json` and `results/benchmark_results.csv` — aggregate metrics with bootstrap 95% confidence intervals and dataset content hash.
