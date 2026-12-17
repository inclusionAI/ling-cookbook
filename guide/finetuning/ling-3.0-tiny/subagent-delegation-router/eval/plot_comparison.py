#!/usr/bin/env python3
"""Generate Base vs Fine-Tuned comparison chart from results/eval_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def plot_comparison_chart(summary: dict[str, Any], out_path: Path) -> Path:
    """Render a side-by-side grouped bar chart comparing Base vs Fine-Tuned metrics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    base_ov = summary["base"]["metrics"]["overall"]
    ft_ov = summary["finetuned"]["metrics"]["overall"]

    metric_specs = [
        ("JSON Valid\nRate", "json_valid_rate", True),
        ("Route Action\nAccuracy", "route_action_accuracy", True),
        ("Exec Mode\nAccuracy", "execution_mode_accuracy", True),
        ("Target Subagent\nF1", "target_subagent_f1", True),
        ("Context Isolation\nF1", "context_isolation_f1", True),
        ("Zero-Leakage\nRate", "zero_leakage_rate", True),
        ("Strict Decision\nMatch", "strict_decision_match", True),
    ]

    labels = [m[0] for m in metric_specs]
    base_vals = [base_ov[m[1]] * 100.0 for m in metric_specs]
    ft_vals = [ft_ov[m[1]] * 100.0 for m in metric_specs]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12.5, 5.6), dpi=180)
    bars_base = ax.bar(
        x - width / 2,
        base_vals,
        width,
        label="Base (Ling-3.0-tiny)",
        color="#94A3B8",
        edgecolor="#475569",
        linewidth=0.8,
    )
    bars_ft = ax.bar(
        x + width / 2,
        ft_vals,
        width,
        label="Fine-Tuned (Surgical MoE LoRA)",
        color="#4F46E5",
        edgecolor="#312E81",
        linewidth=0.8,
    )

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Ling-3.0-tiny Subagent Delegation & Context Isolation Router (OOD Test Set, n=200)",
        fontsize=13,
        fontweight="bold",
        pad=26,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=2,
        frameon=False,
        fontsize=10,
    )

    for bar in bars_base:
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#334155",
        )
    for bar, b_val in zip(bars_ft, base_vals):
        h = bar.get_height()
        delta = h - b_val
        sign = "+" if delta >= 0 else ""
        ax.annotate(
            f"{h:.1f}%\n({sign}{delta:.1f})",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#312E81",
        )

    leak_b = base_ov["context_leakage_rate"] * 100.0
    leak_f = ft_ov["context_leakage_rate"] * 100.0
    sens_b = base_ov["sensitive_leakage_rate"] * 100.0
    sens_f = ft_ov["sensitive_leakage_rate"] * 100.0
    fig.text(
        0.5,
        0.01,
        f"Context Leakage Rate (lower is better): {leak_b:.1f}% -> {leak_f:.1f}%  |  "
        f"Sensitive Secret Leakage: {sens_b:.1f}% -> {sens_f:.1f}%",
        ha="center",
        fontsize=9.5,
        color="#334155",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Plot Base vs Fine-Tuned evaluation comparison."
    )
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    out = plot_comparison_chart(summary, args.out)
    print(f"[Plot] Saved comparison chart to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
