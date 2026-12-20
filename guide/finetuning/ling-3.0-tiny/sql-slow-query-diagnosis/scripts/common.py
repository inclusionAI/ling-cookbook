"""训练、推理和评测共用的输入格式。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "inclusionAI/Ling-3.0-tiny"
FIELDS = ("is_slow_query", "category", "severity", "root_cause", "recommended_index", "rewrite_sql")
SYSTEM = (
    "你是 MySQL 慢查询诊断助手。根据 DDL、SQL 和 EXPLAIN，只输出一个严格 JSON 对象，"
    "禁止 Markdown、思考过程或额外文字。必须且只能包含六个字段：" + "、".join(FIELDS) +
    "。is_slow_query 使用布尔值，root_cause 用中文。无需索引或改写时对应字段填 null。"
    "健康查询使用 false、healthy、none，两个建议字段均为 null。"
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def encode_chat(tokenizer, user, assistant=None, **kwargs):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False, add_generation_prompt=assistant is None,
    )
    inputs = tokenizer(text, add_special_tokens=False, **kwargs)  # 模板已包含特殊标记
    inputs.pop("token_type_ids", None)  # Ling 的 forward 不接受该参数
    return inputs
