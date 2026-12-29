#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_results.py - Generate publication-quality before/after comparison charts (EN & ZH)
from real Base vs. LoRA SciFact evaluation JSON files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_chart(base: dict, ft: dict, out_path: Path, lang: str = "en") -> None:
    b_dev = base["scifact_dev_full"]
    f_dev = ft["scifact_dev_full"]
    b_unseen = base["scifact_dev_unseen_docs"]
    f_unseen = ft["scifact_dev_unseen_docs"]
    b_hn = base["hard_neg_nei_stress"]
    f_hn = ft["hard_neg_nei_stress"]

    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial Unicode MS", "SimHei", "Noto Sans CJK SC"]
        labels = [
            "Strict JSON\nSchema Valid",
            "SciFact Dev\n3-Class Acc",
            "SciFact Dev\nMacro-F1",
            "Abstract\nRationalized F1",
            "Sentence\nEvidence F1",
            "Unseen-Doc\nRationalized F1",
            "Hard-Neg NEI\nRejection Acc",
        ]
        title = "Ling-3.0-tiny Scientific Claim Verification (AllenAI SciFact): Base vs. Surgical MoE LoRA"
        base_label = "Ling-3.0-tiny Base (Zero-Shot)"
        ft_label = "Ling-3.0-tiny + Surgical MoE LoRA (BF16)"
        ylabel = "Score (%)"
    else:
        labels = [
            "Strict JSON\nSchema Valid",
            "SciFact Dev\n3-Class Acc",
            "SciFact Dev\nMacro-F1",
            "Abstract\nRationalized F1",
            "Sentence\nEvidence F1",
            "Unseen-Doc\nRationalized F1",
            "Hard-Neg NEI\nRejection Acc",
        ]
        title = "Ling-3.0-tiny Scientific Claim Verification (AllenAI SciFact): Base vs. Surgical MoE LoRA"
        base_label = "Ling-3.0-tiny Base (Zero-Shot)"
        ft_label = "Ling-3.0-tiny + Surgical MoE LoRA (BF16)"
        ylabel = "Score (%)"

    base_vals = [
        b_dev["schema_valid_rate"],
        b_dev["verdict_accuracy"],
        b_dev["verdict_macro_f1"],
        b_dev["abstract_rationalized"]["f1"],
        b_dev["sentence_selection"]["f1"],
        b_unseen["abstract_rationalized"]["f1"],
        b_hn["nei_rejection_accuracy"],
    ]
    ft_vals = [
        f_dev["schema_valid_rate"],
        f_dev["verdict_accuracy"],
        f_dev["verdict_macro_f1"],
        f_dev["abstract_rationalized"]["f1"],
        f_dev["sentence_selection"]["f1"],
        f_unseen["abstract_rationalized"]["f1"],
        f_hn["nei_rejection_accuracy"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFAFC")

    bars1 = ax.bar(x - width / 2, base_vals, width, label=base_label, color="#94A3B8", edgecolor="#64748B", linewidth=0.8)
    bars2 = ax.bar(x + width / 2, ft_vals, width, label=ft_label, color="#4F46E5", edgecolor="#312E81", linewidth=0.8)

    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=16, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color="#1E293B")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b1, b2, v1, v2 in zip(bars1, bars2, base_vals, ft_vals):
        ax.text(b1.get_x() + b1.get_width() / 2, v1 + 1.2, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#475569")
        delta = v2 - v1
        sign = "+" if delta >= 0 else ""
        ax.text(
            b2.get_x() + b2.get_width() / 2,
            v2 + 1.2,
            f"{v2:.1f}%\n({sign}{delta:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#312E81",
        )

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-json", type=str, required=True)
    ap.add_argument("--ft-json", type=str, required=True)
    ap.add_argument("--out-en", type=str, required=True)
    ap.add_argument("--out-zh", type=str, required=True)
    args = ap.parse_args()

    base = json.loads(Path(args.base_json).read_text(encoding="utf-8"))
    ft = json.loads(Path(args.ft_json).read_text(encoding="utf-8"))
    render_chart(base, ft, Path(args.out_en), lang="en")
    render_chart(base, ft, Path(args.out_zh), lang="zh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
