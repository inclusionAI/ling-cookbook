---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.5
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---
##### Copyright 2026 Ant Group.

Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# Ling-3.0-tiny (7.9B) 使用与提示词指南

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI"><img src="https://img.shields.io/badge/Hugging_Face-inclusionAI-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  </td>
  <td>
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" alt="ModelScope" /></a>
  </td>
  <td>
    <a target="_blank" href="https://x.com/AntLingAGI"><img src="https://img.shields.io/badge/X-@AntLingAGI-000000?style=flat-square&logo=x" alt="X" /></a>
  </td>
  <td>
    <a target="_blank" href="https://discord.com/invite/GNaQc8WC5T"><img src="https://img.shields.io/badge/Discord-Ling_Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
  </td>
</table>

<br><br>

> [!TIP]
> 本指南记录的是一些常见的使用技巧与经验，并非适用于所有场景的唯一最佳实践。如果计划在正式工作中使用，可以在 [ant-ling.com](https://www.ant-ling.com/) 或 [maas.antdigital.com/models](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测，验证不同方案的效果。

本指南面向已经部署好或接入 `Ling-3.0-tiny (7.9B)` 的开发者。常规聊天、翻译和摘要按默认方式即可运行，本文跳过这些基础用法，专门聚焦几个在开发接入时最容易遇到的问题：正确控制 `<think>` 思考开关、调用多个外部工具时防止乱调、输出严格 JSON、处理长文档检索，以及什么时候应该从调提示词转向微调。如果你还没有完成本地部署，请先阅读 [Ling-3.0-tiny (7.9B) 在 Apple Silicon Mac 上的 MLX-LM 部署指南](../../local-deploy/ling-3.0-tiny/mac-mlx-ling-3-tiny-zh.ipynb)（或同目录下的 Ollama / llama.cpp / DGX Spark 部署指南）。

---

## 第一部分：问题和背景

`Ling-3.0-tiny (7.9B)` 是一个总参数量约 7.9B、每次推理实际参与计算的参数约 1.3B 的轻量大语言模型，原生支持 128K 长上下文、默认开启的 `<think>` 思考模式以及 XML 格式的工具调用（`<tool_call>`）。

它的特点是本地运行速度快、内存占用低。由于默认对话模板会打开思考模式，加上模型本身比较轻量，实际调用时容易遇到几类不太直觉的情况：明明在系统提示词里写了关闭思考，结果输出全被包进了未闭合的 `<think>`；做简单字段抽取或长文档查数时开着默认思考，耗时拉长十几倍，甚至用完输出长度返回空字符串；只放一个含 `null` 的示例，反而让模型把原本存在的字段也跟着填成 `null`。针对具体任务选对思考开关、采样温度和提示结构，能明显提高结果的稳定度。

本指南基于以下模型与框架编写：

- 模型：`Ling-3.0-tiny (7.9B)` 的 4-bit 量化版本
- 框架：`mlx-lm 0.32.0`（同样适用于使用官方 `chat_template.jinja` 的 OpenAI 兼容服务端，如 `mlx_lm.server`、vLLM、SGLang 与 llama.cpp）

---

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 希望关闭 `<think>` 思考模式 | 显式向 `apply_chat_template()` 传 `enable_thinking=False`（HTTP 服务通过 `chat_template_kwargs` 传入） | 只在 `system` 消息正文中写 `detailed thinking off` 而不传 `enable_thinking=False` | 官方对话模板默认开启思考模式。如果只在 `system` 里写 `detailed thinking off`，模板末尾仍会拼上 `<role>ASSISTANT</role>\n<think>`，导致模型把正式回答写进未闭合的 `<think>` 里，按 `</think>` 拆结果的解析器会拿到空字符串 |
| 字段抽取、文本分类、严格 JSON 与长文档信息检索 | 关闭思考模式（`enable_thinking=False`），并把采样温度设为 `temperature=0.0` | 在抽取、JSON 或长文档检索任务上保持默认开启思考模式，或沿用 `generation_config.json` 中的 `temperature=1.0` | 在 4-bit 量化版上，对简单抽取、JSON 或上万字文档开着思考模式，模型很容易在 `<think>` 内反复核对直到用完 512 到 2048 个 token，返回空字符串且耗时增加十倍以上；关闭思考并设 `temperature=0.0` 后，响应更快且格式稳定得多 |
| 让模型调用多个外部工具（防乱调、缺参数时追问、同时调多个工具） | 开启思考模式（`enable_thinking=True`，`max_tokens=768` 以上），并在 `system` 中写出三条明确规则（无匹配工具时直接回答、缺少必填参数时不要猜测并追问、有多个独立请求时连续输出多个 `<tool_call>`） | 关闭思考模式直接跑多工具调用，或不写缺少参数时不要瞎猜的规则 | 传入工具列表时，`Ling-3.0-tiny (7.9B)` 的思考过程通常比较简短。如果关闭思考且不加缺参规则，面对缺币种或缺时间的请求，模型容易自行填上默认值（如 `USD` 或虚构日期）去调工具，也容易在需要同时调两个工具时犹豫漏调；开启思考配合三条规则后准确度明显提高 |
| 编写严格 JSON 抽取提示词 | 不放示例、把字段规则和 Schema 写清楚（写明不要输出 Markdown 代码块、枚举值、缺失填 `null` 且不要填「用户」「客户」「未提供」这类泛指词），或者同时提供一正一反两个示例（一条字段完整、一条含 `null`） | 只放一个字段多为 `null` 的示例 | 这类轻量模型很容易照搬唯一示例里的字段值。如果提示词里唯一的示例写了 `"order_id": null`，模型即使看到原文里有明确订单号，也可能照抄填成 `null`；改用不放示例的清晰规则，或一正一反两个示例，可以避免这种偏差 |
| 开启思考模式做数学或逻辑推演 | 留足较大的 `max_tokens`（如 `2048` 以上），配合非零采样温度（如 `temperature=0.6`），并对 `</think>` 未闭合做好兜底；如果 4-bit 版本仍经常反复兜圈，可关闭思考让模型直接分步写出解答，或换用更大参数模型 | 开启思考模式时把 `temperature=0.0` 且 `max_tokens` 设在 `256` 到 `1024` | 在 4-bit 量化下，多步数学和排列组合题开启思考后再把 `temperature` 设为 `0.0`，模型容易在 `<think>` 内反复核对、迟迟不结束，即使给到 4096 个 token 也可能未输出 `</think>`；关闭思考直接按步骤作答，反而能在几百个 token 内快速给出正确结果 |
| 在本地 Python 脚本里加载 `Ling-3.0-tiny (7.9B)` | 在 `mlx_lm.load()` 中传入 `tokenizer_config={"trust_remote_code": True}` | 不带该参数直接调用 `mlx_lm.load()` 跑自动化脚本 | 权重目录包含自定义配置文件，未传 `trust_remote_code=True` 时会在终端停住，等待人工输入 `[y/N]` 确认 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 从自然语言文本里抽取严格 JSON 字段、做工单分类或结构化解析。 | 思考开关：显式传 `enable_thinking=False`<br>采样参数：`temperature=0.0`、`max_tokens=384`<br>提示词：不放示例、写清字段规则和 Schema，禁止 Markdown 代码块和「用户/客户」这类泛指词（若放示例，给一正一反两条，不要只放含 `null` 的一条） |
| 在 3 到 5 个明确工具间选择调用、缺少必填参数时追问、或一轮内同时调用多个工具。 | 思考开关：`enable_thinking=True`、`max_tokens=768`、`temperature=0.0`<br>系统提示词：明确写出「无匹配工具直接文字回答」「缺必填参数不要猜测」「有多个独立请求时连续输出多个 `<tool_call>`」<br>输出解析：解析 `<tool_call>name\n<arg_key>...</arg_key>\n<arg_value>...</arg_value>\n</tool_call>` |
| 在上万 token 的长手册或记录中查找指标，并处理后文修订覆盖前文旧值。 | 思考开关：显式传 `enable_thinking=False`（避免模型在思考中反复复述文档大纲导致超时）<br>采样参数：`temperature=0.0`、`max_tokens=256~512`<br>提示词：在提问中明确提醒关注后文修订是否覆盖前文旧标准 |
| 工具超过 10 个且经常新增、需要严格安全拦截、做细粒度对话记忆更新，或需要极快判断用户是否说完话。 | 方案升级：轻量模型单靠改提示词的稳定度有限，建议直接使用第 3.5 节对应的 `guide/finetuning/ling-3.0-tiny/` 微调方案，或升级至 `Ling-3.0-flash (124B)` |

---

## 第三部分：分节叙述

下面的代码示例基于 `Ling-3.0-tiny (7.9B)` 的 4-bit 量化版本与 `mlx-lm 0.32.0`。如果你通过 `mlx_lm.server` 或 vLLM / SGLang 的 OpenAI 兼容接口调用，同样的提示词规则与 `enable_thinking` 控制方式完全适用。

```{code-cell}
# 用途：加载 Ling-3.0-tiny (7.9B) 的 4-bit 量化版本，并封装通用的思考内容拆分与推理辅助函数。
# 关注点：加载时传入 tokenizer_config={"trust_remote_code": True} 避免交互式确认阻塞；split_thinking() 同时处理模板末尾预填 <think> 和闭合检查。
import json
import re
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

MODEL_PATH = "/Users/sipan/models/Ling-3.0-tiny-4bit"  # 替换为你的本地权重目录或模型仓库
model, tokenizer = load(MODEL_PATH, tokenizer_config={"trust_remote_code": True})


def split_thinking(raw: str, prompt: str) -> tuple[str, str, bool]:
    """拆分思考过程与可见回答，并返回 </think> 是否正常闭合。"""
    if prompt.endswith("<think>"):
        if "</think>" in raw:
            reasoning, _, answer = raw.partition("</think>")
            return reasoning.strip(), answer.strip(), True
        return raw.strip(), "", False
    return "", raw.strip(), True


def run_chat(messages: list[dict], *, tools=None, enable_thinking: bool | None = True, max_tokens: int = 512, temp: float = 0.0, top_p: float = 0.95) -> dict:
    kw = dict(tokenize=False, add_generation_prompt=True)
    if tools is not None:
        kw["tools"] = tools
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    prompt = tokenizer.apply_chat_template(messages, **kw)
    mx.random.seed(42)
    raw = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temp, top_p=top_p), verbose=False)
    reasoning, answer, closed = split_thinking(raw, prompt)
    return {"prompt_tail": prompt[-50:], "reasoning": reasoning, "answer": answer, "closed": closed, "raw": raw}
```

+++

### 3.1 正确关闭思考模式与设置输出长度

`Ling-3.0-tiny (7.9B)` 的官方 `chat_template.jinja` 默认开启思考模式。控制思考开关时有两个注意点：

- 不要只靠在 `system` 里写 `detailed thinking off` 来关闭思考：模板虽然会识别这句文字、不再往 `system` 里追加 `detailed thinking on`，但模板末尾仍然会自动补上一个未闭合的 `<think>` 标签。结果模型会把正式回复写进一个永远不会闭合的 `<think>` 块里，导致按 `</think>` 提取正文的下游代码拿到空字符串。正确做法是始终显式传递 `enable_thinking=False`，让模板在末尾补齐 `<role>ASSISTANT</role>\n<think></think>`。
- 按任务决定开不开思考模式：对于简单抽取、分类、JSON 与长文档检索，关闭思考（`enable_thinking=False`）往往快 7 到 20 倍且不会出现思考用完长度上限的情况；即使是在多步应用题上，4-bit 量化版开启思考并把 `temperature` 设为 `0.0` 时，也容易在 `<think>` 内反复验证直至用完 `max_tokens`（哪怕给到 4096 个 token 仍可能未闭合），而关闭思考直接让模型按步骤写出推导过程，反而能在几百个 token 内快速得到正确结果。

```{code-cell}
# 用途：演示两项思考模式控制要点：
#       1) 在 system 中写 "detailed thinking off"（基线，未正确关闭）vs 显式传 enable_thinking=False（推荐）；
#       2) 简单信息抽取在 enable_thinking=True（用完 256 个 token 返回空答案）vs enable_thinking=False（快速直出）的差异。
# 关注点：运行后重点看 prompt_tail 末尾是 "<think>" 还是 "<think></think>"，以及 closed 与 answer 是否为空。
msg_sys_off = [
    {"role": "system", "content": "你是严谨的助手。\ndetailed thinking off"},
    {"role": "user", "content": "把「苹果、香蕉、橘子」输出成一个 JSON 数组。"},
]

# 对应下方对比表【示例 1A / 基线（未正确关闭）】：漏传 enable_thinking=False，prompt 末尾仍带未闭合 <think>
r_trap = run_chat(msg_sys_off, enable_thinking=None, max_tokens=256, temp=0.0)
print("[未正确关闭] tail=", repr(r_trap["prompt_tail"]), "| closed=", r_trap["closed"], "| answer=", repr(r_trap["answer"]))

# 对应下方对比表【示例 1B / 推荐】：显式传入 enable_thinking=False，prompt 末尾闭合为 <think></think>
r_clean = run_chat(msg_sys_off, enable_thinking=False, max_tokens=256, temp=0.0)
print("[正确关闭] tail=", repr(r_clean["prompt_tail"]), "| closed=", r_clean["closed"], "| answer=", repr(r_clean["answer"]))

# 对应下方对比表【示例 2A / 基线】与【示例 2B / 推荐】：简单发票字段抽取开关思考对比
msg_inv = [{"role": "user", "content": "从下面句子里提取出发票号码和金额（只给结果）：「报销单号 INV-2026-0842，实付人民币 1,280.50 元，开票日期 2026 年 11 月 3 日。」"}]
r_inv_on = run_chat(msg_inv, enable_thinking=True, max_tokens=256, temp=0.0)
r_inv_off = run_chat(msg_inv, enable_thinking=False, max_tokens=256, temp=0.0)
print("[抽取开思考] closed=", r_inv_on["closed"], "| answer=", repr(r_inv_on["answer"]))
print("[抽取关思考] closed=", r_inv_off["closed"], "| answer=", repr(r_inv_off["answer"]))
```

| 编号 | 场景与配置 | 对比定位 | 典型表现 |
| :--- | :--- | :--- | :--- |
| 示例 1A | 只在 `system` 写 `detailed thinking off`，漏传 `enable_thinking=False` | 基线（未正确关闭） | 末尾仍拼出 `<think>`，正文落入未闭合思考块，解析器拿到的可见答案为空 |
| 示例 1B | 显式传入 `enable_thinking=False` | 推荐（效果更好） | 末尾自动闭合为 `<think></think>`，直接返回完整 JSON 数组 |
| 示例 2A | 发票单号抽取配 `enable_thinking=True`、`max_tokens=256`、`temp=0.0` | 基线（过度思考） | 256 个 token 全部消耗在思考中，未闭合 `</think>`，可见答案为空 |
| 示例 2B | 同题改用 `enable_thinking=False`、`max_tokens=256`、`temp=0.0` | 推荐（效果更好） | 约 26 个 token 快速输出准确发票号 `INV-2026-0842` 与金额 `1,280.50 元` |

+++

### 3.2 调用多个外部工具：防止乱调与编造参数

与纯文本抽取正好相反，当你在请求里传入 `tools=[...]` 工具列表时，`Ling-3.0-tiny (7.9B)` 的思考过程通常比较简短，而且**开启思考模式对「缺少必填参数时停止猜测」和「单轮同时调用多个工具」有直接帮助**。

`Ling-3.0-tiny (7.9B)` 的原生工具调用采用 XML 标签格式（而非纯 JSON 字符串）：

```xml
<tool_call>get_weather
<arg_key>city</arg_key>
<arg_value>杭州</arg_value>
<arg_key>date</arg_key>
<arg_value>明天</arg_value>
</tool_call>
```

在 4 个工具的混合测试场景中（单工具调用、无关问题拒绝调用、缺少必填参数追问、同时调用两个工具）：

- 关闭思考且不加约束系统提示词时，面对「把 1000 块换成日元」（缺少源币种）或「加一个体检日历提醒」（缺少时间），模型容易擅自编造 `from_currency="USD"` 或虚构 `start_time="2025-01-01 09:00"` 去调工具，同时请求两个工具时也容易犹豫漏调。
- 开启 `enable_thinking=True`（`max_tokens=768`、`temperature=0.0`）并加上三条明确的系统约束后，无关拒绝、缺参追问与同时调用两个工具都能稳定准确触发。

```{code-cell}
# 用途：演示 Ling-3.0-tiny (7.9B) 的原生 XML 工具调用解析，以及通过「enable_thinking=True + 三条明确约束规则」避免编造缺失参数与漏掉并行调用。
# 关注点：重点观察对「把 1000 块换成日元」（缺源币种）和「查天气 + 查航班」（同时调两个工具）在关思考无规则（基线）与开思考加规则（推荐）下的行为差异。
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市和日期的天气预报",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
                "required": ["city", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "搜索两个城市之间的直飞航班",
            "parameters": {
                "type": "object",
                "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"}},
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "按实时汇率换算货币金额",
            "parameters": {
                "type": "object",
                "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
]

def parse_xml_tool_calls(text: str) -> list[dict]:
    calls = []
    for m in re.finditer(r"<tool_call>\s*([^\s<]+)\s*([\s\S]*?)</tool_call>", text):
        args = {}
        for am in re.finditer(r"<arg_key>(.*?)</arg_key>\s*<arg_value>([\s\S]*?)</arg_value>", m.group(2)):
            raw_v = am.group(2).strip()
            try:
                args[am.group(1).strip()] = json.loads(raw_v)
            except Exception:
                args[am.group(1).strip()] = raw_v
        calls.append({"name": m.group(1).strip(), "arguments": args})
    return calls

sys_tc_strict = (
    "你是一个严谨的工具调用助手。遵守以下三条规则：\n"
    "1. 只有当工具列表里确实存在对应能力时才调用工具；普通知识问答或未覆盖查询必须直接文字回复，不要硬套无关工具。\n"
    "2. 只要缺少任意一个必填参数（如换汇率缺少源币种、查航班缺少出发地），不要猜测或编造默认值，直接向用户追问。\n"
    "3. 如果用户同时提出两个可由工具完成的独立请求，在同一轮连续输出多个 <tool_call>。"
)

q_missing = "帮我把 1000 块换成日元。"
q_parallel = "查一下明天从上海到深圳的航班，再看看明天深圳的天气。"

# 对应下方对比表【示例 3A / 基线】：关闭思考且无缺参规则，模型容易编造 from_currency='USD'
r_tc_base = run_chat([{"role": "user", "content": q_missing}], tools=tools, enable_thinking=False, max_tokens=384, temp=0.0)
print("[缺参 基线]", parse_xml_tool_calls(r_tc_base["answer"]))

# 对应下方对比表【示例 3B / 推荐】：开启思考 + 三条约束规则，正确拒绝编造并追问源币种
r_tc_ok = run_chat([{"role": "system", "content": sys_tc_strict}, {"role": "user", "content": q_missing}], tools=tools, enable_thinking=True, max_tokens=768, temp=0.0)
print("[缺参 推荐] calls=", parse_xml_tool_calls(r_tc_ok["answer"]), "| reply=", r_tc_ok["answer"][:80])

# 对应下方对比表【示例 3C / 推荐】：同时请求两个工具时一次输出 search_flights 与 get_weather
r_tc_par = run_chat([{"role": "system", "content": sys_tc_strict}, {"role": "user", "content": q_parallel}], tools=tools, enable_thinking=True, max_tokens=768, temp=0.0)
print("[并行 推荐]", parse_xml_tool_calls(r_tc_par["answer"]))
```

| 编号 | 配置 | 对比定位 | 典型表现 |
| :--- | :--- | :--- | :--- |
| 示例 3A | `enable_thinking=False`，不写缺参约束规则 | 基线（容易编造参数） | 缺源币种时自行填 `USD` 调汇率工具，缺时间时虚构日期调日历，同时请求两项时犹豫漏调 |
| 示例 3B | `enable_thinking=True`（`max_tokens=768`）+ 三条明确系统约束 | 推荐（效果更好） | 无关问题直接文字回复不乱调，缺参时向用户追问缺失字段不编造 |
| 示例 3C | 同上推荐配置处理同时请求两个工具的提问 | 推荐（效果更好） | 一轮内稳定连续输出多个 `<tool_call>` |

+++

### 3.3 输出严格 JSON：避免被单个示例带偏

在订单抽取、表单解析这类需要程序直接用 `json.loads()` 解析的任务上，有三个注意点：

- 关闭思考模式并把温度降到 `0.0`：`enable_thinking=False`、`temperature=0.0`。如果保持思考开启，模型在 JSON 任务上很容易用完 512 到 2048 个 token 返回空字符串（而且单条耗时可能拉长近二十倍）。
- 不要只放一个含很多 `null` 的示例：如果在提示词里只放 1 个示例，且示例里某个字段（例如 `order_id`）填了 `null`，模型很容易照抄这个写法，在后续明明包含订单号的句子里也把 `order_id` 填成 `null`。建议不放示例、直接把字段规则写清楚，或者同时放一正一反两个示例（一条所有字段都完整，一条包含 `null`）。
- 明确区分泛指词与真实人名：当原文出现「用户发来消息」「收件人没写」这类表述时，这类轻量模型有时会把 `"用户"` 或 `"客户"` 当作人名填入字符串字段；建议在规则里点名禁止把「用户、客户、收件人、未提供」这类泛指词当成姓名，并在业务代码里对 `json.loads()` 结果做一层字段校验。

```{code-cell}
# 用途：演示在 Ling-3.0-tiny (7.9B) 上用「enable_thinking=False + temp=0.0 + 不放示例的清晰 Schema 规则」直接输出可 json.loads() 解析的裸 JSON。
# 关注点：注意规则里明确禁止代码块包裹、写清中文状态到英文枚举的映射，并禁止把「用户/客户/未提供」填进 customer 字段。
schema_desc = (
    '{"order_id": string|null, "customer": string|null, '
    '"status": "pending"|"shipped"|"delivered"|"cancelled", '
    '"total_cny": number|null, "items": [{"name": string, "qty": integer}], "urgent": boolean}'
)

sys_json = (
    "你是严格的数据抽取器。请只输出一个合法 JSON 对象，遵守全部约束：\n"
    f"Schema: {schema_desc}\n"
    "规则：\n"
    "1. 禁止输出 Markdown 代码块标记（如三个反引号）或任何解释文字，首字符必须是 {，末字符必须是 }。\n"
    "2. status 只能取 pending（待发货/待处理）、shipped（已发货）、delivered（已签收/已送达）、cancelled（已取消）之一。\n"
    "3. 原文出现了订单号、真实姓名或金额时必须原样填入；原文未提及真实姓名时 customer 必须填 null，禁止填「用户」「客户」「未提供」。\n"
    "4. urgent 仅在明确提到加急/急单时为 true，其余一律填 false。"
)

# 推荐做法：关闭思考 + temperature=0.0
r_json = run_chat(
    [
        {"role": "system", "content": sys_json},
        {"role": "user", "content": "编号 A-778，张伟订了 1 件冲锋衣，金额 649.9，目前待发货状态，非加急。"},
    ],
    enable_thinking=False,
    max_tokens=384,
    temp=0.0,
)
parsed = json.loads(r_json["answer"])
print("解析成功:", parsed)
```

+++

### 3.4 在长文档中查找信息与处理内容修订

`Ling-3.0-tiny (7.9B)` 原生支持 128K 上下文。在超过 10K token 的长手册或长记录中查找特定数值、甚至处理「后文新修订覆盖前文旧标准」的冲突信息时，同样建议**关闭思考模式（`enable_thinking=False`、`temperature=0.0`）**：

- 关闭思考时，模型可以在几秒内直接定位分散在文档前、中、后段的全部关键记录，并准确采纳后文修订值、指出旧值已作废。
- 如果在长文档检索中保持思考模式开启，模型往往会先在 `<think>` 里逐章复述文档大纲，很容易在 1024 个 token 内用完输出上限导致可见回答为空。

+++

### 3.5 什么时候该从提示词转向微调或更大模型

`Ling-3.0-tiny (7.9B)` 体量较轻（每次推理实际参与计算的参数约 1.3B）。在 3 到 5 个明确工具的调用、单对象 JSON 抽取和长文档查找上，调好思考开关与提示词已经能拿到不错的效果；但如果你的业务遇到下面几类情况，继续反复改提示词的提升会非常有限，建议直接转向微调或更换更大模型：

| 常见情况 | 建议路径 | 参考指南 |
| :--- | :--- | :--- |
| 工具超过 10 个且不断新增，或者无关请求的误调率压不下去 | LoRA / QLoRA 微调工具路由 | [通用工具调用路由（Open-Schema Tool Router）](../../finetuning/ling-3.0-tiny/open-schema-tool-router/open-schema-tool-router-zh.ipynb) |
| 高风险工具需要严格执行放行、二次确认或拦截，不能容忍越权调用 | 微调受限工具安全策略或独立安全闸门 | [Agent 工具调用安全（QLoRA）](../../finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora-zh.ipynb) · [Agent 安全闸门（JEV 决策头）](../../finetuning/ling-3.0-tiny/agent-safety-gate/agent-safety-gate-zh.ipynb) |
| 多轮对话需要严格按证据更新长期记忆，防止在闲聊里误写或无依据改写 | 微调可追溯对话记忆更新 | [可追溯的对话记忆更新引擎](../../finetuning/ling-3.0-tiny/traceable-dialogue-memory/traceable-dialogue-memory-zh.ipynb) |
| 语音交互需要极快判断用户是否说完、是否该打断 | 微调话轮管理决策头 | [全双工语音对话（话轮管理）](../../finetuning/ling-3.0-tiny/full-duplex-turn-taking-lora/full-duplex-turn-taking-lora-zh.ipynb) |
| 业务需要复杂多步逻辑推理、严密代码架构设计或复杂多步规划 | 升级至 `Ling-3.0-flash (124B)`（API 或 DGX Spark 本地部署） | [Ling-3.0-flash 本地部署指南目录](../../local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-zh.ipynb) |

---

## 第四部分：FAQ（按现象查询如何控制）

| 遇到的现象 | 可能的原因 | 建议的调整方法 |
| :--- | :--- | :--- |
| 已经在 `system` 里写了 `detailed thinking off`，但解析出来的正文却是空的 | 只改了 `system` 文本，未传 `enable_thinking=False`，导致模板末尾仍拼上了未闭合的 `<think>` | 显式传 `enable_thinking=False`（见第 3.1 节） |
| 简单抽取、JSON 或长文档问答等了很久，最后返回空字符串 | 保持默认开启思考模式，模型在 `<think>` 内反复核对用完了 `max_tokens` | 对抽取、分类、JSON 和长文档检索统一设 `enable_thinking=False` 与 `temperature=0.0` |
| JSON 抽取里明明有订单号，模型却经常填成 `null` | 提示词里唯一的示例恰好填了 `"order_id": null`，模型照抄了示例里的空值 | 删掉偏空值的单个示例改为清晰规则，或同时放「字段全满 + 含 `null`」一正一反两个示例（见第 3.3 节） |
| 缺少必填参数时模型自己编造了默认值去调用工具 | 关闭思考模式或未在系统提示词中禁止猜测参数 | 开启 `enable_thinking=True`（`max_tokens=768`），并在 `system` 中明确写出缺参时不要猜测、直接追问（见第 3.2 节） |
| 4-bit 量化下做数学或排列组合题，开启思考模式经常跑到几千个 token 仍不结束 | 4-bit 量化叠加思考模式（尤其把 `temperature` 设为 `0.0` 时）容易反复核对、迟迟不结束 | 关闭思考模式让模型直接分步作答，或对复杂推理改用 `Ling-3.0-flash (124B)` |
| 用 `mlx_lm.load()` 跑脚本时卡在 `Do you wish to run the custom code? [y/N]` | 权重目录包含自定义配置文件，未开启信任远程代码选项 | 调用时显式传入 `tokenizer_config={"trust_remote_code": True}` |

---

## 相关文档

- 本地部署指南：[Apple Silicon Mac (MLX-LM)](../../local-deploy/ling-3.0-tiny/mac-mlx-ling-3-tiny-zh.ipynb) · [Apple Silicon Mac (Ollama)](../../local-deploy/ling-3.0-tiny/mac-ollama-ling-3-tiny-zh.ipynb) · [Apple Silicon Mac (llama.cpp)](../../local-deploy/ling-3.0-tiny/mac-llamacpp-ling-3-tiny-zh.ipynb) · [DGX Spark (SGLang)](../../local-deploy/ling-3.0-tiny/dgx-spark-sglang-ling-3-tiny-bf16-zh.ipynb)
- 进阶微调指南：[Open-Schema Tool Router](../../finetuning/ling-3.0-tiny/open-schema-tool-router/open-schema-tool-router-zh.ipynb) · [Agent 工具调用安全](../../finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora-zh.ipynb) · [可追溯对话记忆更新](../../finetuning/ling-3.0-tiny/traceable-dialogue-memory/traceable-dialogue-memory-zh.ipynb)
- 其他模型使用指南：[Ming-3.0-audio-tiny (9.3B)](../ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb) · [Ming-3.0-asr-tiny (~8.6B–9B)](../ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb) · [Ming-3.0-tts-tiny (7.9B)](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb)
