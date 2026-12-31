#!/usr/bin/env python3
"""
CIPHER Scientific Visualization Suite (Deliverable D6)
Generates publication-quality figures from benchmark_results.json and ablation_results.json:
  1. fig1_calibration_curves.png
  2. fig2_risk_coverage.png
  3. fig3_cost_performance_frontier.png
  4. fig4_distribution_shift.png
  5. fig5_ablations.png
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "verbalised_confidence": "#64748B",
    "token_entropy": "#0EA5E9",
    "fixed_self_consistency": "#F59E0B",
    "static_multi_signal": "#8B5CF6",
    "adaptive_multi_signal": "#0F766E",
}

LABELS = {
    "verbalised_confidence": "Verbalised Conf. (1x)",
    "token_entropy": "Token Entropy (1x)",
    "fixed_self_consistency": "Fixed Self-Consistency (5x)",
    "static_multi_signal": "Static Multi-Signal (5x)",
    "adaptive_multi_signal": "CIPHER Adaptive (Ours)",
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def plot_calibration(data: dict, out_dir: Path, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.3, label="Perfect Calibration")
    for m in data["overall_metrics"]:
        bins = [b for b in m["calibration_bins"] if b["count"] > 0]
        if not bins:
            continue
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["empirical_accuracy"] for b in bins]
        name = m["method"]
        lw = 2.4 if name == "adaptive_multi_signal" else 1.6
        ax.plot(xs, ys, marker="o", lw=lw, color=PALETTE.get(name, "#334155"),
                label=f"{LABELS.get(name, name)} (ECE={m['ece']:.3f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(f"Reliability Diagrams (Calibration Curves){suffix}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_calibration_curves.png")
    plt.close(fig)


def plot_risk_coverage(data: dict, out_dir: Path, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for m in data["overall_metrics"]:
        curve = m["risk_coverage_curve"]
        if not curve:
            continue
        xs = [p["coverage"] for p in curve]
        ys = [p["selective_risk"] for p in curve]
        name = m["method"]
        lw = 2.5 if name == "adaptive_multi_signal" else 1.6
        ax.plot(xs, ys, lw=lw, color=PALETTE.get(name, "#334155"),
                label=f"{LABELS.get(name, name)} (AURC={m['aurc']:.3f})")
    ax.set_xlabel("Coverage (Fraction of Accepted Predictions)")
    ax.set_ylabel("Selective Risk (Error Rate on Accepted)")
    ax.set_title(f"Risk–Coverage Curves{suffix}")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_risk_coverage.png")
    plt.close(fig)


def plot_cost_frontier(data: dict, out_dir: Path, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for m in data["overall_metrics"]:
        name = m["method"]
        tokens = m["avg_generated_tokens"]
        aurc = m["aurc"]
        ci_lo = m["aurc_ci"]["ci_lower"]
        ci_hi = m["aurc_ci"]["ci_upper"]
        yerr = [[max(0.0, aurc - ci_lo)], [max(0.0, ci_hi - aurc)]]
        size = 140 if name == "adaptive_multi_signal" else 85
        ax.errorbar(tokens, aurc, yerr=yerr, fmt="o", capsize=4,
                    color=PALETTE.get(name, "#334155"), markersize=np.sqrt(size),
                    label=LABELS.get(name, name))
        ax.annotate(LABELS.get(name, name), (tokens, aurc),
                    textcoords="offset points", xytext=(7, 5), fontsize=8.5)
    ax.set_xlabel("Average Generated Tokens per Query (Lower is Cheaper)")
    ax.set_ylabel("AURC with 95% Bootstrap CI (Lower is Better)")
    ax.set_title(f"Compute–Reliability Cost Frontier{suffix}")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_cost_performance_frontier.png")
    plt.close(fig)


def plot_distribution_shift(data: dict, out_dir: Path, suffix: str) -> None:
    shifts = ["in_distribution", "paraphrased", "complex", "cross_domain"]
    methods = ["token_entropy", "fixed_self_consistency", "adaptive_multi_signal"]
    lookup = {(m["method"], m["condition"]): m["aurc"] for m in data["shifted_metrics"]}
    present_shifts = [s for s in shifts if any((m, s) in lookup for m in methods)]
    if not present_shifts:
        return

    x = np.arange(len(present_shifts))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, method in enumerate(methods):
        vals = [lookup.get((method, s), 0.0) for s in present_shifts]
        ax.bar(x + (i - 1) * width, vals, width, label=LABELS[method], color=PALETTE[method])
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n").title() for s in present_shifts])
    ax.set_ylabel("AURC (Lower is Better)")
    ax.set_title(f"Selective Prediction Under Distribution Shift{suffix}")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_distribution_shift.png")
    plt.close(fig)


def plot_ablations(ablation_path: Path, out_dir: Path, suffix: str) -> None:
    if not ablation_path.exists():
        return
    with ablation_path.open("r", encoding="utf-8") as f:
        entries = json.load(f)

    names = [e["ablation_name"].replace("Ablation_", "") for e in entries]
    aurcs = [e["overall"]["aurc"] for e in entries]
    tokens = [e["overall"]["avg_generated_tokens"] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    y = np.arange(len(names))
    colors = ["#0F766E" if i == 0 else "#64748B" for i in range(len(names))]
    ax1.barh(y, aurcs, color=colors)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("AURC (Lower is Better)")
    ax1.set_title("Ablation Impact on AURC")

    ax2.barh(y, tokens, color=colors)
    ax2.set_xlabel("Avg. Generated Tokens")
    ax2.set_title("Ablation Impact on Token Cost")

    fig.suptitle(f"CIPHER Ablation Study (A–G){suffix}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_ablations.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CIPHER scientific figures.")
    parser.add_argument("--results-json", default="results/benchmark_results.json")
    parser.add_argument("--ablation-json", default="results/ablation_results.json")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    setup_style()
    with open(args.results_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = " [Mock Dry-Run]" if data.get("model_metadata", {}).get("is_simulated") else ""

    plot_calibration(data, out_dir, suffix)
    plot_risk_coverage(data, out_dir, suffix)
    plot_cost_frontier(data, out_dir, suffix)
    plot_distribution_shift(data, out_dir, suffix)
    plot_ablations(Path(args.ablation_json), out_dir, suffix)
    print(f"Saved figures to {out_dir}/")


if __name__ == "__main__":
    main()
