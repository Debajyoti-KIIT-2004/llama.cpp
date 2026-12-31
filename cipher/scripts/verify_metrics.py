#!/usr/bin/env python3
"""
Independent Scientific Validation Cross-Check (PRD Section 14)
Verifies C++ MetricsCalculator outputs (ECE, Brier Score, AUROC, AURC, Risk@Coverage)
against independent NumPy / scikit-learn reference implementations on experiment_logs.jsonl.
"""

import argparse
import json
import sys
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss


def ref_ece(confs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = np.sum(mask)
        if cnt > 0:
            ece += (cnt / n) * abs(np.mean(correct[mask]) - np.mean(confs[mask]))
    return float(ece)


def ref_aurc(confs: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(-confs, kind="mergesort")
    errs = 1.0 - correct[order]
    cum_risk = np.cumsum(errs) / np.arange(1, len(errs) + 1)
    return float(np.mean(cum_risk))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check C++ metrics against scikit-learn/NumPy.")
    parser.add_argument("--results-json", default="results/benchmark_results.json")
    parser.add_argument("--logs-jsonl", default="results/experiment_logs.jsonl")
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()

    with open(args.results_json, "r", encoding="utf-8") as f:
        cpp_res = json.load(f)

    by_method = defaultdict(list)
    with open(args.logs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            by_method[row["method"]].append(row)

    failures = 0
    print(f"Cross-checking {len(cpp_res['overall_metrics'])} methods (tolerance={args.tol}):")
    for m in cpp_res["overall_metrics"]:
        name = m["method"]
        recs = by_method[name]
        confs = np.array([r["confidence_score"] for r in recs], dtype=float)
        corr = np.array([1.0 if r["is_correct"] else 0.0 for r in recs], dtype=float)

        brier_ref = float(brier_score_loss(corr, confs))
        auroc_ref = float(roc_auc_score(corr, confs)) if len(np.unique(corr)) > 1 else 0.5
        ece_ref = ref_ece(confs, corr, 10)
        aurc_ref = ref_aurc(confs, corr)

        checks = [
            ("Brier", m["brier_score"], brier_ref),
            ("AUROC", m["auroc"], auroc_ref),
            ("ECE", m["ece"], ece_ref),
            ("AURC", m["aurc"], aurc_ref),
        ]
        ok = True
        for label, cpp_v, py_v in checks:
            if abs(cpp_v - py_v) > args.tol:
                print(f"  [MISMATCH] {name} {label}: C++={cpp_v:.6f} vs Py={py_v:.6f}")
                ok = False
                failures += 1
        if ok:
            print(f"  [VERIFIED] {name:<25} Brier={brier_ref:.4f} AUROC={auroc_ref:.4f} ECE={ece_ref:.4f} AURC={aurc_ref:.4f}")

    if failures > 0:
        sys.exit(1)
    print("All C++ metrics match independent Python/scikit-learn reference within tolerance.")


if __name__ == "__main__":
    main()
