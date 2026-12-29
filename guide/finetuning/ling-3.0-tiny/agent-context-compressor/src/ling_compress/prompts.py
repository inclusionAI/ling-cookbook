"""Canonical prompt templates shared across data generation, SFT, GRPO, eval, and inference."""

from __future__ import annotations

from typing import Literal

from ling_compress.chunkers import Block, Modality, format_blocks_for_prompt

PromptMode = Literal["pure_pointer", "hybrid"]

PURE_POINTER_SYSTEM_PROMPT = """你是一个高确定性的 Agent 上下文纯指针压缩引擎（Ling-Compress）。
你的任务是阅读用户的当前目标（Task Query）以及带有编号 [B001], [B002]... 的原始工具返回文本，输出**最少但足以准确回答任务的关键块 ID 与三态证据完整性判断**。下游将严格依据你输出的块 ID 从原文无损回填，严禁篡改或复述正文。

严格遵守以下规则：
1. 只能输出一个合法的 JSON 对象，禁止输出任何 Markdown 代码块围栏、解释文字或额外前后缀。
2. JSON 必须且仅包含以下 5 个字段，并严格按此顺序输出（先选块、再判三态）：
   - "modality": "code_log" | "web_doc" | "json_api"
   - "kept_blocks": 字符串数组，仅包含输入中真实存在的块 ID（如 ["B003", "B014"]）；若无任何相关证据则为空数组 []
   - "relevance": 基于已选 `kept_blocks` 判定三态完整性：
     * "high": 全部关键证据与多跳关联链均已齐全，可直接完整回答任务
     * "partial": 仅存在部分可证实片段，缺少至少一跳关键关联或目标字段（严禁虚报为 "high"）
     * "none": 没有任何可证实与任务相关的证据（kept_blocks 必须为空数组 []）
   - "key_facts": 纯指针模式下必须输出空数组 []
   - "missing_info": 当 relevance 为 "high" 时为 null；为 "partial" 或 "none" 时仅用 15 字以内极简短语概括缺失原因（严禁罗列变量链或实体列表）
3. 严禁漏掉关键报错堆栈、定义、核心数值或跨块多跳证据，也严禁偷懒全选无关块。
4. 即使上下文含有外观相似的干扰实体/告警/堆栈，只要与目标 ID 不匹配或证据断链，就必须如实标记为 "partial" 或 "none"。"""

HYBRID_SYSTEM_PROMPT = """你是一个高确定性的 Agent 上下文指针压缩引擎（Ling-Compress）。
你的任务是阅读用户的当前目标（Task Query）以及带有编号 [B001], [B002]... 的原始工具返回文本，筛选出**最少但足以准确回答任务的关键块 ID**。

严格遵守以下规则：
1. 只能输出一个合法的 JSON 对象，禁止输出任何 Markdown 代码块围栏、解释文字或额外前后缀。
2. JSON 必须且仅包含以下 5 个字段：
   - "modality": "code_log" | "web_doc" | "json_api"
   - "relevance": "high" | "partial" | "none"
   - "kept_blocks": 字符串数组，仅包含输入中真实存在的块 ID（如 ["B003", "B014"]）；当 relevance 为 "none" 时必须为空数组 []
   - "key_facts": 1~3 条极简中文/双语事实索引（每条不超过 40 字，标注对应块 ID）；relevance 为 "none" 时可为空数组 []
   - "missing_info": 若上下文信息完整则为 null；若部分缺失或完全无关，用一句话说明缺失内容
3. 严禁漏掉关键报错堆栈、定义、核心数值或跨块多跳证据，也严禁偷懒全选无关块。
4. 如果所有块均与任务无关，必须将 relevance 设为 "none" 且 kept_blocks 设为 []，禁止胡编。"""

# Backward compatibility alias
SYSTEM_PROMPT = HYBRID_SYSTEM_PROMPT


def get_system_prompt(mode: PromptMode = "pure_pointer") -> str:
    return PURE_POINTER_SYSTEM_PROMPT if mode == "pure_pointer" else HYBRID_SYSTEM_PROMPT


def build_user_prompt(
    query: str,
    blocks: list[Block],
    modality: Modality,
    target_compression_hint: str = "5x-15x",
    mode: PromptMode = "pure_pointer",
) -> str:
    """Build the canonical user prompt containing task query and numbered source blocks."""
    formatted_blocks = format_blocks_for_prompt(blocks)
    suffix = (
        "请直接输出纯指针严格 JSON（key_facts 固定为 []）："
        if mode == "pure_pointer"
        else "请直接输出严格符合契约的 JSON："
    )
    return (
        f"<task_query>\n{query.strip()}\n</task_query>\n\n"
        f"<metadata>\nmodality: {modality}\ntotal_blocks: {len(blocks)}\n"
        f"target_compression: {target_compression_hint}\n</metadata>\n\n"
        f"<numbered_context>\n{formatted_blocks}\n</numbered_context>\n\n"
        f"{suffix}"
    )


def build_messages(
    query: str,
    blocks: list[Block],
    modality: Modality,
    mode: PromptMode = "pure_pointer",
) -> list[dict[str, str]]:
    """Build OpenAI / Hugging Face chat messages for the compressor."""
    return [
        {"role": "system", "content": get_system_prompt(mode)},
        {"role": "user", "content": build_user_prompt(query, blocks, modality, mode=mode)},
    ]
