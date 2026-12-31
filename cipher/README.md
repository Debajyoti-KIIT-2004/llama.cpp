# CIPHER

**Compute-Adaptive Uncertainty Estimation for Small Language Models**

CIPHER is a modular C++20 research framework investigating uncertainty estimation, adaptive inference, and selective prediction in resource-constrained language models.

The project explores how multiple uncertainty signals can guide inference-time computation, allowing a model to allocate additional sampling when predictions are uncertain and abstain when reliability is insufficient.

CIPHER integrates with [llama.cpp](https://github.com/ggml-org/llama.cpp) and supports local quantized GGUF models, with a CPU-oriented development and evaluation workflow.

> **Research status:** Engineering and validation prototype. Authentic GSM8K integration and smoke testing are implemented. Large-scale empirical evaluation and claims of performance improvement remain future work.

## Research Motivation

Small language models offer lower inference costs and can run on local hardware, but their predictions may be unreliable, particularly when uncertainty is poorly estimated.

CIPHER investigates three related questions:

1. Can multiple uncertainty signals provide more useful reliability estimates than individual signals?
2. Can adaptive sampling allocate inference computation more efficiently than fixed sampling?
3. Can calibrated reliability estimates support selective prediction through acceptance and abstention decisions?

The framework measures prediction quality alongside inference cost rather than treating accuracy as the only objective.

## Architecture

CIPHER is organised into seven logical layers:

1. **Configuration:** Experiment parameters, model settings, budgets and calibration configuration.
2. **Dataset Management:** JSONL loading, explicit dataset splits, validation and leakage checks.
3. **Inference:** Native llama.cpp integration, GGUF model execution, replay and mock backends.
4. **Uncertainty Extraction:** Predictive entropy, verbalised confidence, semantic disagreement and shift-related indicators.
5. **Reliability Estimation:** Calibration and confidence estimation using multiple uncertainty features.
6. **Adaptive Sampling:** Budget-constrained sampling and accept/abstain decisions.
7. **Evaluation:** Benchmark execution, calibration metrics, selective prediction metrics and experiment logging.

## Core Capabilities

### Uncertainty Estimation

- Token-level predictive entropy.
- Verbalised confidence parsing.
- Semantic disagreement across multiple generations.
- Distribution-related indicators, including vocabulary and structural features.

### Reliability Calibration

- Logistic regression with L2 regularisation.
- Feature normalisation.
- Validation-based regularisation selection.
- Prefix-based calibration examples.
- Group-aware sample weighting to prevent multiple prefixes from disproportionately weighting individual questions.
- Isotonic calibration support.

### Adaptive Inference

- Dynamic allocation of additional model generations.
- Configurable inference-call and generated-token budgets.
- Confidence-based stopping.
- Selective prediction through acceptance and abstention.

### Evaluation

- Accuracy and coverage.
- Selective risk.
- Expected Calibration Error (ECE).
- Brier score.
- AUROC and AURC.
- Risk–coverage analysis.
- Inference calls and generated-token accounting.
- Calibration and validation overhead instrumentation.

## Technology Stack

- C++20
- llama.cpp
- GGUF quantized language models
- CMake
- Python 3
- JSONL and Parquet datasets
- PyArrow for authentic GSM8K conversion

## Repository Structure

```text
cipher/
├── CMakeLists.txt
├── Makefile
├── README.md
├── configs/
│   ├── default_experiment.json
│   ├── qwen_gsm8k_authentic_smoke.json
│   └── qwen_gsm8k_authentic_smoke_128.json
├── data/
│   ├── authentic/
│   │   └── gsm8k/
│   │       ├── source/
│   │       ├── manifest.json
│   │       ├── gsm8k_cipher.jsonl
│   │       └── gsm8k_smoke.jsonl
│   └── ...
├── include/cipher/
├── src/
├── tests/
├── scripts/
│   └── convert_gsm8k.py
├── docs/
└── paper/
```

## Build

CIPHER is developed alongside llama.cpp.

From the CIPHER project directory:

```bash
cmake -B build-native \
  -DCIPHER_ENABLE_LLAMACPP=ON \
  -DLLAMACPP_DIR=..

cmake --build build-native -j 4
```

Run the test suite:

```bash
./build-native/cipher_tests
```

**Current validation:** 41 tests passing, 0 failing.

## Dataset Preparation

CIPHER includes synthetic development datasets and an authentic GSM8K conversion pipeline.

The authentic GSM8K source contains:

- 7,473 training examples.
- 1,319 official test examples.

The conversion script extracts final numerical answers and creates explicit calibration, validation and test partitions.

Run:

```bash
source .venv-data/bin/activate

python3 scripts/convert_gsm8k.py

./build-native/cipher validate-dataset \
  --input data/authentic/gsm8k/gsm8k_cipher.jsonl
```

The source files and conversion manifest are retained to support reproducibility.

## Running an Authentic GSM8K Smoke Experiment

The current smoke configuration uses Qwen2.5-1.5B-Instruct in Q4_K_M quantization.

Run:

```bash
./build-native/cipher benchmark \
  --config configs/qwen_gsm8k_authentic_smoke.json
```

A second configuration increases the generation-token limit:

```bash
./build-native/cipher benchmark \
  --config configs/qwen_gsm8k_authentic_smoke_128.json
```

The smoke experiment uses five held-out test examples. It is intended to validate the execution pipeline and inspect inference behaviour, not to establish statistically reliable performance comparisons.

## Scientific Integrity and Limitations

CIPHER distinguishes between synthetic development experiments and authentic benchmark evaluation.

Important limitations:

- The current authentic GSM8K smoke evaluation contains only five test examples.
- Accuracy and calibration estimates from this sample are not statistically conclusive.
- The current Qwen2.5-1.5B smoke results do not demonstrate an improvement in prediction accuracy from increasing the generation-token limit.
- Consensus agreement does not guarantee answer correctness.
- Distribution-shift generalisation requires larger, properly designed evaluations.
- Synthetic dataset results must not be presented as authentic benchmark performance.

No claim of state-of-the-art performance or statistically established improvement is made.

## Reproducibility

Benchmark runs export:

- Experiment configuration snapshots.
- Aggregate benchmark results in JSON and CSV.
- Per-sample experiment logs.
- Calibration model parameters and metadata.
- Dataset content hashes.
- Inference-call and generated-token information.

These records support inspection of individual predictions and inference decisions.

## Project Status

**Implemented**
- C++20 framework and llama.cpp integration.
- Multi-signal uncertainty extraction.
- Reliability calibration.
- Group-aware calibration weighting.
- Adaptive sampling and inference budgets.
- Explicit dataset splits and leakage checks.
- Authentic GSM8K conversion.
- Automated unit and scientific validation tests.

**Ongoing**
- Larger authentic benchmark evaluation.
- More rigorous distribution-shift experiments.
- Further analysis of answer extraction and consensus limitations.
- Research-level statistical evaluation.

---

**CIPHER — Exploring compute-adaptive reliability estimation for small language models.**
