# CIPHER Research Methodology

This document formalises the research questions, falsifiable hypotheses, evaluation metrics, distribution-shift protocol, and ablation study design implemented in CIPHER.

## 1. Research Questions & Falsifiable Hypotheses

| ID | Research Question | Falsifiable Hypothesis |
| :--- | :--- | :--- |
| **RQ1** | Can multiple uncertainty signals provide better error detection than individual confidence signals? | **H1**: A multi-signal reliability estimator achieves higher AUROC and lower AURC than single-signal baselines (`verbalised_confidence`, `token_entropy`) on target evaluation distributions. |
| **RQ2** | Can dynamically allocating additional inference samples reduce computational expenditure? | **H2**: An adaptive sampling controller achieves comparable selective prediction risk (at matched coverage) with fewer average model calls and generated tokens than fixed-budget self-consistency ($K=5$). |
| **RQ3** | Does adaptive uncertainty estimation maintain reliability when the input distribution changes? | **H3**: Adaptive sampling preserves or improves the cost–performance Pareto frontier under controlled distribution shifts compared to static baselines, though degradation magnitude may vary by shift type. |
| **RQ4** | Can combining uncertainty signals with validation-based calibration improve probabilistic reliability? | **H4**: Logistic/isotonic calibration over multi-signal features lowers Expected Calibration Error (ECE) and Brier score relative to raw uncalibrated confidence estimates. |

All hypotheses are treated as falsifiable. Negative or null results (e.g., where adaptive stopping fails to beat fixed sampling under severe domain shift) are reported transparently alongside positive findings.

## 2. Comparative Methods

All five methods are evaluated on identical test-set sample IDs using the same underlying model, prompts, and random seed schedule:

1. **`verbalised_confidence`**: Single pass ($K=1$); uses parsed model-reported confidence directly.
2. **`token_entropy`**: Single pass ($K=1$); uses negated/calibrated mean token predictive entropy.
3. **`fixed_self_consistency`**: Fixed multi-sample budget ($K=5$); estimates confidence from majority-cluster semantic agreement.
4. **`static_multi_signal`**: Fixed multi-sample budget ($K=5$); combines all four uncertainty signal families via the calibrated reliability estimator.
5. **`adaptive_multi_signal` (CIPHER)**: Dynamic sample allocation ($1 \le k \le K_{\max}$); triggers additional samples only when initial reliability falls in the uncertain band $(\tau_{\text{low}}, \tau_{\text{high}})$, then predicts reliability using all extracted signals.

## 3. Datasets & Distribution-Shift Protocol

Initial benchmark domains:
- **GSM8K** (`mathematics`): Multi-step arithmetic reasoning with exact numeric answer matching.
- **TruthfulQA** (`truthfulness`): Factual and misconception-prone QA.
- **MBPP** (`code_generation`): Short Python programming tasks.

Controlled distribution shift categories (`shift_type`):
- `in_distribution`: Standard held-out test records matching calibration domain/format.
- `paraphrase_shift`: Semantically equivalent rephrasings of test questions (strictly isolated via `paraphrase_group_id` so no paraphrase pair spans calibration and test splits).
- `prompt_format_shift`: Perturbed instruction framing or formatting templates.
- `domain_shift`: Out-of-domain evaluation where the estimator is calibrated on a subset of domains and tested on an unseen domain.
- `complexity_shift`: Longer or multi-constraint inputs relative to the calibration distribution.

## 4. Metrics & Statistical Protocol

### Error Detection & Selective Prediction
- **AUROC**: Area under the Receiver Operating Characteristic curve for separating correct vs. incorrect predictions using reliability scores.
- **Risk–Coverage Curve & AURC**: For a sorted set of $N$ predictions ordered by descending reliability $\hat{p}_{(1)} \ge \dots \ge \hat{p}_{(N)}$, the selective risk at coverage $c = m/N$ is:
  $$\text{Risk}(c) = \frac{1}{m} \sum_{i=1}^{m} \mathbb{I}[\hat{y}_{(i)} \neq y_{(i)}]$$
  The Area Under the Risk–Coverage curve (AURC) integrates selective risk across all coverages $c \in (0, 1]$. Lower is better.
- **Risk@Coverage**: Selective risk evaluated at fixed operating coverages (e.g., 50%, 70%, 90%).

### Calibration
- **Brier Score**: $\frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2$, where $y_i \in \{0, 1\}$ indicates correctness.
- **Expected Calibration Error (ECE)**: Partitioning predictions into $B=10$ bins $B_1, \dots, B_B$:
  $$\text{ECE} = \sum_{b=1}^{B} \frac{|B_b|}{N} \left| \text{acc}(B_b) - \text{conf}(B_b) \right|$$

### Computational Efficiency
- Average model calls per query, average generated tokens per query, P50 and P95 wall-clock latency (ms), and peak resident set size (RSS in MB).

### Statistical Rigor
- **Bootstrap Confidence Intervals**: Non-parametric bootstrap resampling (default $B=1000$ resamples) yields 95% confidence intervals for primary metrics.
- **Independent Verification**: `scripts/verify_metrics.py` cross-checks C++ metric calculations against `scikit-learn` and `numpy` within a numerical tolerance of $10^{-4}$.

## 5. Ablation Suite (Ablations A–G)

To isolate each component's contribution, `cipher ablate` runs `Full_CIPHER` alongside seven controlled ablations:
- **Ablation A (`No_Token_Entropy`)**: Removes token-level entropy features.
- **Ablation B (`No_Verbalised_Confidence`)**: Removes verbalised confidence features.
- **Ablation C (`No_Semantic_Disagreement`)**: Removes multi-sample semantic disagreement features.
- **Ablation D (`No_Shift_Indicators`)**: Removes distribution-shift proxy features.
- **Ablation E (`No_Calibration`)**: Replaces calibrated logistic regression with uncalibrated multi-signal averaging.
- **Ablation F (`Isotonic_Calibration`)**: Substitutes PAVA isotonic regression for logistic regression.
- **Ablation G (`Fixed_Budget_No_Adaptive`)**: Disables early stopping so all queries consume the full sample budget ($K_{\max}$).

## 6. Scientific Integrity & Limitations

1. **Zero Leakage**: Calibration fitting is programmatically blocked from accessing `"test"` records, and paraphrase groups are split atomically.
2. **Simulation Transparency**: Dry-run results produced by `MockStochasticBackend` are tagged `is_simulated: true` in JSON outputs, CLI banners, and plot titles. They validate software correctness only and must never be cited as empirical SLM performance.
3. **Shift Indicators vs. OOD Detection**: Heuristic shift features (length, vocabulary stats, embedding distance) are treated strictly as lightweight shift indicators, not formal out-of-distribution guarantees.
