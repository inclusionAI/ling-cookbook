"""Render paired retrospective scores on a common 0–100% axis."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(report, path):
    names = ("Schema pass", "Routing macro-F1", "Input guard F1", "Output guard F1",
             "Output recall", "Reason accuracy")
    sizes = ("123 cases", "29 routes", "56 inputs", "38 drafts", "16 violations", "16 violations")
    blue, teal, ink = "#567393", "#00796B", "#182E45"
    fig = plt.figure(figsize=(10, 5.45), dpi=150)
    ax = fig.add_axes([.25, .13, .53, .65])
    fig.text(.032, .918, "Medical routing and safety checks", fontsize=18, color=ink, weight="bold")
    fig.text(.033, .854, "123 retrospective cases   /   29 routing · 56 input safety · 38 draft review",
             fontsize=10, color="#485D71")
    fig.text(.828, .803, "Base", weight="bold", color=blue, ha="center", fontsize=10)
    fig.text(.939, .803, "v1 LoRA", weight="bold", color=teal, ha="center", fontsize=10)
    for i, (name, size) in enumerate(zip(names, sizes)):
        y = 5 - i
        ax.text(-42, y+.08, name, va="center", color=ink, fontsize=10, weight="bold")
        ax.text(-42, y-.22, size, va="center", color="#597084", fontsize=8.5)
        ax.axhline(y-.5, color="#EEF2F5", lw=.85, zorder=0)
    for key, color, offset, col in (("base", blue, .13, 109), ("v1", teal, -.13, 130)):
        d = report[key]["regression_123"]
        post = d["post_guard"]
        values = (d["json_schema_compliance"], d["router"]["macro_f1"], d["pre_safety"]["f1"],
                  post["f1"], post["recall"], post["blocked_reason_accuracy"])
        for i, v in enumerate(values):
            ax.barh(5-i+offset, v, height=.195, color=color, zorder=2)
            ax.text(col, 5-i, f"{v:.2f}%", ha="center", va="center", color=color,
                    weight="bold", fontsize=10)
    ax.set(xlim=(0, 100), ylim=(-.5, 5.5), yticks=[], xticks=range(0, 101, 20))
    ax.grid(axis="x", color="#E3E9ED", lw=.8)
    ax.tick_params(axis="x", length=0, pad=7, colors="#597084", labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.033, .024, "Higher is better. Scores replayed from archived predictions. The 84 new cases are excluded.",
             color="#485D71", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=Path("results/v1_replay.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/v1_comparison.png"))
    args = ap.parse_args()
    draw(json.loads(args.report.read_bytes()), args.out)
