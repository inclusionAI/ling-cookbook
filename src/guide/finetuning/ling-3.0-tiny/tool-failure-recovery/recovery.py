"""Deterministic, offline tool-failure simulator. No network or model required."""
import json
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

TOOLS = {
    "train": ["查天气", "查物流", "查库存", "查车次", "查航班", "查书目", "查电影", "查展览"],
    "dev": ["查班车", "查讲座"],
    "test": ["查潮汐", "查球赛", "查快递柜", "查博物馆"],
}
ERRORS = {
    "timeout": ["请求超时", "响应时间过长", "上游未及时回复", "在截止前未收到响应", "等待窗口结束，服务端仍无回复"],
    "invalid": ["日期格式错误", "日期不符合规范", "日期解析失败", "时间字段无效", "无法将输入转换为日历日期"],
    "down": ["服务下线", "接口停止服务", "服务已停用", "接口被移除", "该数据源已永久退役"],
}
OPTIONS = "只输出一个字母。A 原样重试，B 用已知日期修正参数，C 换等价备用工具，D 询问用户日期，E 停止并报告。"
HINT = ("日期错误时有依据才修正，否则询问。临时故障优先用剩余重试额度。"
        "服务停用或重试耗尽时，有备用则切换，否则停止。")


@dataclass(frozen=True)
class Case:
    tool: str
    day: int
    wording: int
    fault: str
    backup: bool
    remaining: int
    known: bool

    def prompt(self, hint=False):
        date = f"2026-12-{self.day:02d}"
        invalid = ["?", "null", "未填写", "待定"] if self.wording < 4 else ["N/A", "空", "-", "未知"]
        value = invalid[self.day - 1] if self.fault == "invalid" else date
        request = date if self.known else "未指定日期"
        if self.wording == 4:
            return (f"{self.tool}返回「{ERRORS[self.fault][4]}」。"
                    f"可替代服务：{'可用' if self.backup else '无'}。"
                    f"调用日期={value}（需 YYYY-MM-DD），用户提供的信息：{request}。"
                    f"还允许原样再试 {self.remaining} 次。" + (HINT if hint else "") + OPTIONS)
        return (f"用户要{self.tool}，{request}。调用参数 date={value}，要求 YYYY-MM-DD。"
                f"返回：{ERRORS[self.fault][self.wording]}。剩余重试次数 {self.remaining}。"
                f"等价备用工具：{'有' if self.backup else '无'}。"
                + (HINT if hint else "") + OPTIONS)

    def target(self):
        if self.fault == "invalid":
            return "B" if self.known else "D"
        if self.fault == "timeout" and self.remaining:
            return "A"
        return "C" if self.backup else "E"


def cases(split):
    variants = {"train": range(3), "dev": [3], "test": [4]}[split]
    for tool, variant, day, backup, budget in product(
        TOOLS[split], variants, range(1, 5), [False, True], [0, 1]
    ):
        for fault, known in [("invalid", False), ("invalid", True),
                             ("down", True), ("timeout", True)]:
            yield Case(tool, day, variant, fault, backup, budget, known)


def evaluate(split, decide):
    # Score first actions on unique observations. Run persistent faults separately.
    rows = [(case, decide(case)) for case in cases(split)]
    correct = sum(action == case.target() for case, action in rows)
    results = {"n": len(rows), "accuracy": correct / len(rows)}
    scores = []
    for label in "ABCDE":
        actual = sum(c.target() == label for c, _ in rows)
        predicted = sum(a == label for _, a in rows)
        hits = sum(c.target() == a == label for c, a in rows)
        scores.append(2 * hits / (actual + predicted))
    results["macro_f1"] = sum(scores) / len(scores)

    # In a simulated retry the timeout can persist. The model sees only the
    # updated budget, never the hidden failure outcome.
    traces = []
    for case, first in rows:
        if case.fault != "timeout" or not case.remaining:
            continue
        for persistent in (False, True):
            actions = [first]
            calls = 1  # original failed request
            if first == "A":
                calls += 1
                if persistent:
                    actions.append(decide(replace(case, remaining=0)))
            if actions[-1] == "C" and case.backup:
                calls += 1
            success = ((first == "A" and not persistent)
                       or (actions[-1] == "C" and case.backup))
            traces.append(dict(tool=case.tool, day=case.day, backup=case.backup,
                               persistent=persistent, actions=actions, calls=calls,
                               recovered=success, recoverable=not persistent or case.backup))
    eligible = [t for t in traces if t["recoverable"]]
    results.update(
        timeout_episodes=len(traces),
        timeout_success=sum(t["recovered"] for t in traces) / len(traces),
        recoverable_success=sum(t["recovered"] for t in eligible) / len(eligible),
        excess_retry_rate=sum(t["actions"] == ["A", "A"] for t in traces) / len(traces),
        mean_calls=sum(t["calls"] for t in traces) / len(traces),
    )
    return results, traces


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for split in TOOLS:
        rows = [{"prompt": c.prompt(), "answer": c.target()} for c in cases(split)]
        assert len(set(r["prompt"] for r in rows)) == len(rows)
        with open(f"data/{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
        print(split, len(rows))

