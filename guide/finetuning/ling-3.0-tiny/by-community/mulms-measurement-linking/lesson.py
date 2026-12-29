"""Read four real A/B decisions on one synthetic sentence. Python standard library only."""

import argparse
import math
from pathlib import Path

from corpus import VALUE, lines, prompt, questions, read, surface

ROOT = Path(__file__).resolve().parent
TRUTH = {(0, VALUE, 2), (1, VALUE, 3)}


def loss(margin, positive):
    """Two-class cross entropy, with no sentence weighting. Stable even for large logits."""
    z = -margin if positive else margin
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def show_score(name, selected):
    tp = len(selected & TRUTH)
    fp = len(selected - TRUTH)
    fn = len(TRUTH - selected)
    print(f"{name}　命中 {tp}，错连 {fp}，漏连 {fn}，本句 F1 为 {2*tp/(2*tp+fp+fn):.1%}")


def lesson(index, guess, folder):
    def example(tag):
        rows = lines(folder / (tag + "_examples.jsonl"))
        return next(row for row in rows if row["doc"] == "demo-b")

    x = example("base")
    y = example("tuned")
    if any(x[k] != y[k] for k in ("text", "entities", "uid")):
        raise ValueError("Examples do not match")
    if [surface(x, i) for i in range(4)] != ["length", "width", "18 mm", "4 mm"]:
        raise ValueError("Use the original synthetic demo-b")
    keys = [(i, k, j) for _, i, j, k in questions([x])]
    if len(keys) != 4 or not TRUTH <= set(keys):
        raise ValueError("Wrong candidates")
    for row in (x, y):
        if [tuple(d["edge"]) for d in row["decisions"]] != keys:
            raise ValueError("Wrong decision order")
        actual = {tuple(edge) for edge in row["edges"]}
        if actual != {tuple(d["edge"]) for d in row["decisions"] if d["a_minus_b"] > 0}:
            raise ValueError("Score and output disagree")

    print("自造练习，未用于训练和正式计分。下表重放已保存的完整模型预测。\n")
    print(x["text"])
    print("长和宽分别为 18 mm 和 4 mm。A 表示连线，B 表示不连。\n")
    print("题号     候选关系          句意    原模型    微调后")
    for n, (i, k, j) in enumerate(keys):
        flags = [(i, k, j) in TRUTH] + [r["decisions"][n]["accepted"] for r in (x, y)]
        answers = "         ".join("A" if a else "B" for a in flags)
        print(f"{n+1:>3}      {surface(x,i):6} → {surface(x,j):5}       {answers}")
    print()
    if guess:
        show_score("你的选择", {edge for edge, g in zip(keys, guess, strict=True) if g == "A"})
    for label, row in (("原模型", x), ("微调后", y)):
        show_score(label, {tuple(edge) for edge in row["edges"]})

    i, k, j = keys[index - 1]
    mode = read(ROOT / "results/validation_modes.json")["selected"]
    print(f"\n第 {index} 题，核对送给模型的消息（聊天模板之前）")
    for msg in prompt(x, i, j, k, mode=mode):
        print(msg["content"])
    print("\n两个端点在原句中的字符范围，右端不含")
    for idx in (i, j):
        a, b, _ = x["entities"][idx]
        print(f"[{a}, {b})  {x['text'][a:b]}")
    print("\nA 的原始分数减 B 的原始分数，大于零才连。")
    expected = keys[index - 1] in TRUTH
    for label, row in (("原模型", x), ("微调后", y)):
        diff = row["decisions"][index - 1]["a_minus_b"]
        print(f"{label}　分差 {diff:+.4f}　单题交叉熵 {loss(diff,expected):.4f}")
    print("交叉熵越小，分数越偏向练习答案。这里只演示未加权单题损失，不会改动模型。")
    print("同一句的四题可以一起答错。比较模型请看按论文分开的完整测试结果。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--guess", type=str.upper, help="Four choices in order, e.g. BBAA")
    parser.add_argument("--outputs", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.guess is not None and (len(args.guess) != 4 or set(args.guess) - set("AB")):
        parser.error("--guess must consist of four letters from A and B")
    lesson(args.question, args.guess, args.outputs)
