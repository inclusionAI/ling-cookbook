---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

- 感谢 [@123456789532](https://github.com/123456789532) 提供此微调用例。

Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# 校园通知转日程 JSON：在 Colab L4 上用 BF16 LoRA 微调 Ling-3.0-tiny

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
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square" alt="ModelScope" /></a>
  </td>
</table>

<br><br>

+++

## 1. 这个任务会做什么

班级群、社团群和教务处每天都会发大量通知：“下礼拜四 20:15 沙龙，地点由研究生楼 602 改为综合楼 502”“课程论文需在下周日 11:00 前提交”“降温了大家注意保暖”。这个用例把这类杂乱的中文通知转成一条可以直接写进日历的严格 JSON：

```json
{"is_event": true, "title": "大模型应用技术沙龙", "event_type": "lecture", "start_time": "2027-04-29T20:15", "end_time": null, "location": "综合楼502", "action_required": null}
```

难点不在“学会输出 JSON”，而在三件事上：

- **相对时间换算**：“下周X”“后天”“礼拜六晚上”都要根据通知发送时间算成绝对日期，还会跨周、跨月、跨年。
- **缺失字段输出 null**：通知没写结束时间、地点或要求时必须输出 `null`，不能编造。
- **拒识非日程消息**：闲聊、取消通知、放假通知、没有具体日期的事务提醒都要判为 `is_event: false`。

本教程在一张 Google Colab L4（22GB）上用 **BF16 LoRA**（不量化）微调 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)，195 步训练约 2.3 小时。在 150 条合成测试集上，“开始和结束时间都对”的比例从 Base 3-shot 的 0.591 提升到 0.969，7 个字段全对的比例从 0.433 提升到 0.933；在 26 条脱敏后的真实通知上，“开始和结束时间都对”从 0.579 提升到 0.842，非日程消息拒识率从 0.429 提升到 1.000。

+++

## 2. 注意事项

- 这是一个**单事件抽取**任务：一条通知只输出一个日程。一条通知里包含多个事件，或者需要结合上下文才能理解的通知（比如“同上”“时间另行通知”），都不在范围内。
- 时间仍会算错：合成测试集上约 3% 的日程、真实通知上 19 条里有 3 条的开始或结束时间不对（见第 7 节）。实际写入日历前，应当让用户确认；也可以打开步骤 7 介绍的规则校验 `--check-time`。
- **输入里的日期表写法必须和 adapter 训练时一致**。当前代码默认的写法对应 Release `v1.1`；如果使用旧的 `v1.0`，推理时要加 `--calendar grid`。
- 真实通知测试集只有 26 条，用来验证合成数据上的结论在真实分布上是否成立，数字的波动较大（1 条约等于 4 个百分点）。
- **加载模型时必须使用 `attn_implementation="eager"`**。默认的 sdpa 会让模型中的 MLA 注意力层变成双向的，训练时会偷看答案，详见第 8 节。

+++

## 3. 模型与微调框架介绍

| 项目 | 说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（总参数 7.9B，单 token 激活 1.3B），代码 revision 固定为 `9a98e35fe1c9ee255f78dd64771c7ae15a799481` |
| 模型结构 | 24 层混合注意力：每 4 层中 3 层为 KDA 线性注意力，第 3/7/11/15/19/23 层为 MLA；第 0 层为稠密 MLP，其余为 MoE |
| 微调框架 | `transformers==4.57.6` 自带的 `Trainer` + `peft==0.22.0` + `flash-linear-attention==0.5.2`，不使用 TRL |
| 精度 | BF16 加载与训练，不量化（底座显存约 15.8GB） |
| LoRA 配置 | `r=16, lora_alpha=32, lora_dropout=0.05`，挂在两种注意力的全部投影上（KDA 的 `q/k/v/o_proj`，MLA 的 `q_a/q_b/kv_a_proj_with_mqa/kv_b_proj/dense`），共 102 个模块、561 万可训练参数（0.071%）；不训练门控和路由专家 |
| 数据与结果 | [`data/`](data/)（训练 800 + 240 / 验证 100 + 140 / 合成测试 150 + 140 / 真实测试 26）、[`results/`](results/)（指标、逐条预测与训练日志） |
| 发布的 adapter 与数据集 | LoRA adapter：[GitHub Release `v1.1`](https://github.com/123456789532/notice-to-calendar-lora/releases/tag/v1.1)（`notice-to-calendar-lora-adapter.zip`，约 21MB）；数据集与评测集就是本目录的 [`data/`](data/) |

为什么用 BF16 LoRA 而不是 4-bit QLoRA：在 L4 上实测，BF16 训练比 4-bit 快约 2 倍（1.99 vs 4.18 s/条），生成快约 2.3 倍；而且训练和评测用的是同一个未量化的底座，对比更干净。显存不足时可以退回 QLoRA（见第 8 节）。

+++

## 4. 设备要求

| 项目 | 配置与实测耗时 |
| :--- | :--- |
| GPU | Google Colab NVIDIA L4（22GB）。最长的训练样本为 782 token，bs=4 能通过步骤 4 的显存测试（余量不少于 1.5GB） |
| 训练 | 3 个 epoch、195 步，约 2.3 小时（约 43 s/步；前 1–2 步包含 Triton 编译，会更慢） |
| 评测 | 逐条贪心生成，约 9 s/条；三种模式 × 176 条共约 1.3 小时 |
| 无 GPU | 可以直接用 `results/predictions_*.jsonl` 复算全部指标（第 6 节步骤 3） |
| 只想体验推理 | 跑完步骤 1 后直接跳到步骤 7，会自动下载作者发布的 adapter，约 10 分钟 |

整个 Notebook 在 Colab 中从上往下运行即可，运行时类型选择 **L4 GPU**。每一步都支持断线后重跑续上。

+++

## 5. 任务分析

### 输入与输出格式

模型的用户输入由三部分组成：带星期几的基准时间（通知发送时间）、由基准时间确定性生成的“本周 + 下周”日期表（每天一行），以及通知原文：

```text
reference_time: 2027-04-19T11:11 周一
calendar:
本周一/周一/今天=2027-04-19
本周二/周二/明天=2027-04-20
本周三/周三/后天=2027-04-21
本周四/周四/大后天=2027-04-22
本周五/周五=2027-04-23
本周六/周六=2027-04-24
本周日/周日=2027-04-25
下周一=2027-04-26
下周二=2027-04-27
下周三=2027-04-28
下周四=2027-04-29
下周五=2027-04-30
下周六=2027-05-01
下周日=2027-05-02
notice_text: 大家好，通知一下，大模型应用技术沙龙的时间是下礼拜四 20:15，地点由研究生楼602改为综合楼502，请大家注意。
```

日期表把“下周四是几号”从心算变成了查表：等号左边是通知里可能出现的说法，右边是完整日期，模型找到说法后照抄即可。“周X”只挂在当天或之后最近的那一行，和下面的消歧约定一致。它完全由 `reference_time` 推出，实际应用里程序同样能算出来，没有引入额外信息。第 7 节有三种输入写法的对比。

输出是 7 个键的单个 JSON 对象，不带解释和代码块：

| 键 | 取值 |
| :--- | :--- |
| `is_event` | `true` / `false`。为 `false` 时其余字段全部为 `null` |
| `title` | 通知中的事件名称 |
| `event_type` | `meeting`（会议）、`deadline`（截止提交）、`lecture`（讲座/分享会）、`exam`（考试/答辩）、`activity`（文体/社团/志愿/比赛）、`other`（其他日程） |
| `start_time` / `end_time` | `YYYY-MM-DDTHH:MM`；只有日期或只说“上午/晚上”时用 `YYYY-MM-DD`；未提及为 `null` |
| `location` | 地点，线上会议号也写在这里；未提及为 `null` |
| `action_required` | 需要参与者做的事（“扫码报名”“带学生证”）；未提及为 `null` |

训练、评测和推理使用同一个 system prompt（[`common.py`](common.py) 中的 `SYS_PROMPT`），对话模板关闭 thinking（`enable_thinking=False`），监督目标是 JSON 加结束符 `<|role_end|>`。

### 消歧约定

合成数据的真值由程序计算，因此规则本身必须没有歧义。下表的约定同时写进了 system prompt：

| 场景 | 约定 |
| :--- | :--- |
| 一周的范围 | 周一至周日 |
| “本周X” | 基准日所在自然周的周X |
| “下周X” | 下一个自然周的周X（基准日是周一时，“下周三”也不是两天后） |
| 只说“周X” | 基准日当天或之后最近的周X |
| “明天 / 后天 / 大后天” | 基准日 +1 / +2 / +3 天 |
| 没写年份的日期（“1月5日”） | 基准日之后最近的那一天 |
| 只说上午/下午/晚上，没有具体时刻 | 只输出日期，不编造钟点 |
| “X点前提交 / 截止” | `event_type=deadline`，截止时间写入 `end_time`，`start_time=null` |
| 给出时长（“大概一个小时”） | `end_time = start_time + 时长` |
| 时间或地点有变更 | 只输出变更后的值 |
| 取消、放假、闲聊、转发新闻、没有任何具体日期的事务通知 | `is_event=false` |

### 数据集构造

训练、验证和合成测试集采用“反向合成”：先由程序生成真值，再让大模型把它改写成自然的通知，最后由程序校验。

1. **程序生成真值**（[`data/build_skeletons.py`](data/build_skeletons.py)、[`data/time_rules.py`](data/time_rules.py)）：随机生成基准时间、事件槽位和时间表达（如“下礼拜四 20:15”），按上面的约定算出绝对时间；另有一个独立实现的求解器做交叉断言。
2. **大模型改写**（[`data/paraphrase_llm.py`](data/paraphrase_llm.py)，使用 Ling-3.0-flash，OpenAI 兼容接口）：把槽位改写成群聊、教务处等不同风格的通知，要求时间表达、地点和要求逐字保留，可以加寒暄、表情和无关信息。
3. **自动校验**（[`data/checks.py`](data/checks.py)、[`data/validate_and_split.py`](data/validate_and_split.py)、[`data/audit.py`](data/audit.py)）：schema 合法；时间表达、地点、要求必须原样出现在通知里；不能多出别的时间或地点；负样本不能含时间词；不通过的样本回退或丢弃。
4. **防泄漏**：训练/验证的基准日期在 2025-08-25 ~ 2026-07-15，测试集在 2026-08-25 ~ 2027-07-15；模板、寒暄语、闲聊素材和改写风格分成互不重叠的 A、B 两组，训练/验证用 A 组，测试用 B 组；训练集中与验证/测试集 5-gram Jaccard ≥ 0.8 的样本被删除。
5. **人工复核**：150 条合成测试集逐条人工复核，150/150 无误（[`data/review_test_result.json`](data/review_test_result.json)）。
6. **日期专项数据**（[`data/build_run4.py`](data/build_run4.py)）：前两轮训练后剩余的错误集中在日期上，因此追加 240 条训练样本，按“大后天”“这周X”“下周X”等说法和星期几做均衡，并加入“具体流程另行通知”（仍是日程）与“时间另行通知”（不是日程）的对照；另建两个各 140 条的评测集 `val_dates` 和 `test_dates`，7 种日期说法各 20 条。这三个文件直接由模板渲染，不经过大模型改写，也没有逐条人工复核；真值同样由求解器给出，日期区间和 A/B 组的隔离方式与上面相同。

| 划分 | 条数 | 标准 | 截止 | 边界场景 | 负样本 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 800 | 360 | 160 | 160 | 120 |
| `val.jsonl` | 100 | 45 | 20 | 20 | 15 |
| `test.jsonl` | 150 | 45 | 30 | 52 | 23 |
| `train_extra.jsonl` | 240 | 日期专项 180、模糊时段 20、细节待定 20 | | | 20 |
| `val_dates.jsonl` / `test_dates.jsonl` | 各 140 | 7 种日期说法各 20 | | | 0 |
| `test_real.jsonl` | 26 | 19 条日程（讲座 8、截止 3 等） | | | 7 |

“边界场景”包括跨周、跨年、改时间、改地点、模糊时段、给出时长、绝对星期、线上会议等子类型。测试集特意加重了边界场景和截止类的比例，因为 Base 在简单通知上已经不差。

**真实测试集** `test_real.jsonl` 来自作者所在班级、社团和学院群的真实通知：收集 30 条，删去 4 条多事件或依赖上下文的，剩下 26 条。脚本先替换人名、电话、链接、会议号和课程代码，泛化学校和校区名称，并生成初版标签，再由作者逐条核对后定稿。这部分只用于评测，没有进入训练。

### 目录文件结构

```text
notice-to-calendar-lora/
├── requirements.txt            # 锁定版本的依赖
├── common.py                   # SYS_PROMPT、输入拼接（含日期表）、目标格式、schema 校验
├── model_utils.py              # eager 加载 + 因果性自检
├── infer.py                    # 单条推理脚本
├── time_check.py               # 可选的时间校验（infer.py --check-time）
├── data/
│   ├── build_skeletons.py      # 程序生成真值与模板文本
│   ├── time_rules.py           # 相对时间表达生成器与求解器
│   ├── slots.py                # 事件名、地点、模板等素材（A/B 两组）
│   ├── paraphrase_llm.py       # 大模型改写（OpenAI 兼容接口，只用标准库）
│   ├── checks.py / audit.py    # 逐字校验与语义一致性扫描
│   ├── validate_and_split.py   # 校验、去重、切分，输出 stats.json
│   ├── build_run4.py           # 生成日期专项数据（下面三个文件）
│   ├── train_extra.jsonl / val_dates.jsonl / test_dates.jsonl
│   ├── train.jsonl / val.jsonl / test.jsonl / test_real.jsonl
│   ├── stats.json
│   └── review_test_result.json # 测试集人工复核记录
├── train/
│   ├── check_loss.py           # 训练前预检：注意力因果性 + loss 错位
│   └── train_lora.py           # BF16 LoRA 训练（--mem-test 测显存，--resume 续训）
├── eval/
│   ├── run_inference.py        # 三种模式逐条生成（GPU）
│   ├── evaluate.py             # 指标、对比图、bad case（CPU，确定性）
│   ├── compare_runs.py         # 两次训练在验证集上的对比与采用判定
│   └── analyze_errors.py       # 按字段和子类型拆分错误
└── results/
    ├── eval_summary.json       # 全部指标
    ├── predictions_*.jsonl     # 三种模式 × 两个测试集的逐条输出
    ├── bad_cases.txt / error_analysis.txt
    ├── test_dates/             # run3 与 run4 在日期专项测试集上的指标和逐条输出
    ├── train_log.json / train_config.json
    ├── requirements-colab.txt  # 完整依赖版本（run3 时记录，run4 锁定的依赖版本相同）
    └── val_compare_run2_vs_run3.txt / val_compare_run3_vs_run4.txt
```

+++

## 6. 操作步骤

### 步骤 1：安装依赖并获取代码

`flash-linear-attention` 0.6.x 和 transformers 5.x 都与模型代码不兼容，必须先卸载 Colab 里可能已有的版本，再用一条命令装完：

```{code-cell} ipython3
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip uninstall -q -y flash-linear-attention fla-core
!pip install -q "transformers==4.57.6" "flash-linear-attention==0.5.2" "peft==0.22.0" "accelerate==1.16.0"
```

安装时 pip 会报 `huggingface-hub` 与 Colab 预装的 gradio、diffusers 版本冲突，不影响本教程，可以忽略。后续运行时 PEFT 会提示“transformers < 5.6 的支持将在下一个版本移除”，这也是 `peft` 要锁定在 0.22.0 的原因。

只拉取本教程所在的目录：

```{code-cell} ipython3
import os

RECIPE = "guide/finetuning/ling-3.0-tiny/notice-to-calendar-lora"
if not os.path.exists("/content/ling-cookbook"):
    !git clone -q --depth 1 --filter=blob:none --sparse https://github.com/inclusionAI/ling-cookbook.git /content/ling-cookbook
    !git -C /content/ling-cookbook sparse-checkout set {RECIPE}
%cd /content/ling-cookbook/{RECIPE}
```

下面的 `sh()` 会实时打印命令输出，命令失败时直接报错。Colab 里 `!python ...` 失败不会中断“全部运行”，后面的步骤会在错误的前提下继续跑，所以关键步骤都用它执行。训练输出默认写到 Google Drive，断线后不会丢：

```{code-cell} ipython3
import importlib.metadata as md
import json
import subprocess

import torch

assert torch.cuda.is_available(), "没有 GPU：请把运行时类型改成 L4 GPU"
vers = {p: md.version(p) for p in ["torch", "transformers", "flash-linear-attention", "peft", "accelerate"]}
print(json.dumps(vers, indent=1))
assert vers["transformers"].startswith("4.") and not vers["flash-linear-attention"].startswith("0.6")


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    assert p.wait() == 0, f"命令失败（退出码 {p.returncode}）：{cmd}"


USE_DRIVE = True  # 不想挂载 Drive 就改成 False，输出写到当前目录的 outputs/
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/notice-to-calendar-lora"
else:
    OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
```

+++

### 步骤 2：查看训练样本

```{code-cell} ipython3
from common import SYS_PROMPT, build_user_text, to_target

rec = json.loads(open("data/train.jsonl", encoding="utf-8").readline())
print(SYS_PROMPT, "\n")
print(build_user_text(rec["reference_time"], rec["notice_text"]), "\n")
print(to_target(rec["output"]))
```

+++

### 步骤 3：无 GPU 复算指标（可选）

`eval/evaluate.py` 是纯 Python 的确定性脚本。用仓库里的逐条预测就能复算第 7 节的全部指标，并重新生成对比图和 bad case 列表：

```{code-cell} ipython3
sh("python eval/evaluate.py --selftest")
sh("python eval/evaluate.py --results-dir results")
sh("python eval/evaluate.py --splits test_dates --results-dir results/test_dates/run4")
```

主要指标的定义：

| 指标 | 定义 |
| :--- | :--- |
| JSON 合法率 | 去掉首尾空白后直接 `json.loads` 成功，且键集合与 schema 完全一致（不提取代码块，不做修补） |
| Event F1 / 负样本拒识率 | `is_event` 的 F1；真值为 `false` 时预测也为 `false` 的比例 |
| 开始+结束时间都对 | 在真值为日程的样本上，`start_time` 与 `end_time` 都和真值完全相等 |
| 无编造率 | 真值为日程且某个字段为 `null` 时，预测也为 `null` 的比例 |
| 字段综合分 | 7 个字段的平均：布尔、枚举、时间严格匹配，文本字段标准化后算字符级 F1；JSON 不合法记 0 分 |
| 完全匹配率 | 7 个字段全部满分的比例 |

+++

### 步骤 4：训练前预检

[`train/check_loss.py`](train/check_loss.py) 只做前向，检查两件事：

1. **注意力是否因果**：把序列后半段的 token 全部换掉，前半段的输出应当不变。由于 MoE 的 bf16 计算会随同一次前向中的其他 token 变化，差异不会严格为 0，所以和“输入不变、只换同一个 batch 里的另一条序列”的噪声基准对比，判据是 KL ≤ 3 × 噪声基准 + 2e-3。实测 eager 下 KL 约 1e-2，与噪声基准（0.8–1.2e-2）同一量级；sdpa 下为 0.1–0.2，高出一个数量级。
2. **loss 是否正确错位**：手动按“下一个 token”计算的交叉熵应当与模型返回的 loss 一致。

然后用最长的 4 条训练样本测一次峰值显存：

```{code-cell} ipython3
sh("python train/check_loss.py")
sh("python train/train_lora.py --mem-test")
```

`--mem-test` 会先做因果自检，再报告峰值显存和每条样本的耗时。L4 上自检部分的实测输出：

```text
因果自检  替换未来: argmax一致率=0.980  平均KL=2.26e-03  最大KL=1.36e-02  ...
          噪声基准: argmax一致率=0.980  平均KL=3.46e-03  最大KL=2.80e-02  ...
trainable params: 5,609,472 || all params: 7,898,999,328 || trainable%: 0.0710
LoRA modules: 102
```

如果脚本提示显存余量不足 1.5GB 或报 OOM，就在下一步的训练命令后加上 `--bs 2 --grad-accum 8`（有效 batch 不变，慢约 20%）。训练第一步可能打印一条 `CUDACachingAllocator ... memory allocation failed with OOM`，这是分配器释放缓存并重试之前的一次失败尝试，只要训练继续就可以忽略。

+++

### 步骤 5：BF16 LoRA 训练

[`train/train_lora.py`](train/train_lora.py) 自行渲染 prompt 和 completion，只对 completion（目标 JSON + `<|role_end|>`）计算 loss；右侧填充、attention_mask 全 1，填充位置的 label 为 -100。主要超参数：

| 超参数 | 取值 |
| :--- | :--- |
| 批次 | `per_device_train_batch_size=4`，`gradient_accumulation_steps=4`（有效 batch 16） |
| 轮数与步数 | 3 个 epoch，共 195 步（1040 条训练样本），每个 epoch 在验证集上评估并保存，取 eval_loss 最低的 checkpoint |
| 学习率 | `2e-4`，cosine，warmup 5% |
| 其他 | 梯度检查点（`use_reentrant=False`，不开会 OOM）、`group_by_length=True`、不打包、`seed=42` |

```{code-cell} ipython3
RUN = f"{OUT}/run"
sh(f"python train/train_lora.py --out-dir {RUN} --resume")

log = json.load(open(f"{RUN}/train_log.json", encoding="utf-8"))
print("best:", log["best_checkpoint"], "eval_loss:", log["best_eval_loss"])
for h in log["log_history"]:
    if "eval_loss" in h:
        print(f"epoch {h['epoch']:.0f}  eval_loss {h['eval_loss']:.4f}")
```

作者的一次训练（[`results/train_log.json`](results/train_log.json)）中，训练 loss 的变化如下：

```text
{'loss': 0.0634, 'grad_norm': 0.2998, 'learning_rate': 8e-05, 'epoch': 0.08, 'step': 5}
{'loss': 0.0041, 'grad_norm': 0.0978, 'learning_rate': 0.000161, 'epoch': 1.0, 'step': 65}
{'loss': 0.0006, 'grad_norm': 0.0196, 'learning_rate': 5.65e-05, 'epoch': 2.0, 'step': 130}
{'loss': 0.0006, 'grad_norm': 0.0721, 'learning_rate': 1.44e-08, 'epoch': 3.0, 'step': 195}
```

三个 epoch 的 eval_loss 依次为 0.0066、0.0047、0.0041，取第 3 个 epoch。起点只有 0.06，是因为 loss 只算在 JSON 上，其中大部分 token（键名、标点、照抄的标题和地点）Base 本来就能预测对；`check_loss.py` 会打印目标里交叉熵最高的几个 token，可以看到 Base 在哪些位置拿不准。**如果几十步内 loss 就降到 0.0000，基本可以断定注意力泄漏了**（见第 8 节），这时不要继续评测。

这次训练在第 1 个 epoch 之后中断过一次，用 `--resume` 从第 65 步的 checkpoint 续跑，所以日志里的 `train_runtime`（5605 s）只包含后 130 步；约 43 s/步，折算 195 步约 2.3 小时。

+++

### 步骤 6：三种模式推理与评测

三种模式使用同一个 BF16 底座、同一个 system prompt 和同样带日期表的输入，都是逐条贪心生成，`max_new_tokens=256`：

| 模式 | 说明 |
| :--- | :--- |
| `base_zeroshot` | 底座 + system prompt |
| `base_fewshot` | 底座 + 3 个固定示例（训练集里的普通会议、截止、取消各一条，用多轮对话形式给出） |
| `lora` | 底座 + 本教程训练的 LoRA adapter |

每条输出写完立即落盘，断线后重跑同一条命令会跳过已完成的样本：

```{code-cell} ipython3
RES = f"{OUT}/results"
sh(f"python eval/run_inference.py --mode lora --adapter {RUN}/adapter --out-dir {RES}")
sh(f"python eval/run_inference.py --mode base_zeroshot --out-dir {RES}")
sh(f"python eval/run_inference.py --mode base_fewshot --out-dir {RES}")
sh(f"python eval/evaluate.py --results-dir {RES}")
sh(f"python eval/analyze_errors.py . {RES}")
```

```{code-cell} ipython3
from IPython.display import Image, display
display(Image(f"{RES}/comparison.png"))
```

+++

### 步骤 7：单条推理

[`infer.py`](infer.py) 加载底座和 adapter，对一条通知做抽取，并用 schema 校验输出。如果步骤 5 训练过，就用训练得到的 adapter；否则从 GitHub Release 下载作者发布的 adapter 并校验 SHA-256。不加 `--notice` 时会跑内置的几条示例：

```{code-cell} ipython3
RUN = f"{OUT}/run"
ADAPTER = f"{RUN}/adapter"  # 步骤 5 训练得到的 adapter
if not os.path.exists(f"{ADAPTER}/adapter_model.safetensors"):
    # 没有自己训练时，下载作者发布的 adapter
    import hashlib
    ADAPTER_URL = "https://github.com/123456789532/notice-to-calendar-lora/releases/download/v1.1/notice-to-calendar-lora-adapter.zip"
    !wget -q -O /content/adapter.zip {ADAPTER_URL}
    !unzip -q -o /content/adapter.zip -d /content/released
    ADAPTER = "/content/released/adapter"
    sha = hashlib.sha256(open(f"{ADAPTER}/adapter_model.safetensors", "rb").read()).hexdigest()
    assert sha == "23cc484f1bdbd81fd334053f5a74d6c9155127d1f06bbc962eafb2fd7faa09ad", "adapter 文件校验失败，请重新下载"
print("adapter:", ADAPTER)
sh(f"python infer.py --adapter {ADAPTER}")
sh(f'python infer.py --adapter {ADAPTER} --reference-time 2026-12-28T09:00 '
   f'--notice "原定周四的组会改到下周一上午10点，地点不变，还是信息楼A座303。"')
```

`--reference-time` 是通知的发送时间，不填时取当前北京时间。只想查看拼好的输入时，可以加 `--print-prompt`，这时不加载模型。

用作者训练的 adapter 跑内置示例，实测输出如下：

```text
基准时间：2026-12-17T10:30 周四
通知：@全体成员 下周三下午3点在教三楼201开班会，请大家准时参加。
输出：{"is_event": true, "title": "班会", "event_type": "meeting", "start_time": "2026-12-23T15:00", "end_time": null, "location": "教三楼201", "action_required": "准时参加"}

基准时间：2026-12-17T10:30 周四
通知：期末课程报告请于本周五中午12点前提交到学习通，逾期不收。
输出：{"is_event": true, "title": "期末课程报告", "event_type": "deadline", "start_time": null, "end_time": "2026-12-18T12:00", "location": "学习通", "action_required": null}

基准时间：2026-12-28T09:00 周一
通知：原定周四的组会改到下周一上午10点，地点不变，还是信息楼A座303。
输出：{"is_event": true, "title": "组会", "event_type": "meeting", "start_time": "2027-01-04T10:00", "end_time": null, "location": "信息楼A座303", "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：社团迎新晚会定在后天晚上，具体节目单另行通知。
输出：{"is_event": false, "title": null, "event_type": null, "start_time": null, "end_time": null, "location": null, "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：期末周大家注意休息，图书馆这几天人很多，记得早点去占座哈哈
输出：{"is_event": false, "title": null, "event_type": null, "start_time": null, "end_time": null, "location": null, "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：因天气原因，原定本周六上午的校园定向越野赛取消，改期时间另行通知。
输出：{"is_event": false, "title": null, "event_type": null, "start_time": null, "end_time": null, "location": null, "action_required": null}
```

6 条里错了 1 条：“后天晚上”的迎新晚会被判成了非日程，应为 `is_event: true`、`start_time` 为 `2026-12-19`。可能是“另行通知”和训练集里取消通知的说法相近；追加数据里特意加了 20 条“具体流程另行通知”的正样本，仍没有解决这一条。

#### 可选：用规则校验时间

加上 `--check-time` 后，[`time_check.py`](time_check.py) 会从通知原文里找出日期和钟点，和模型输出核对，结果另起一行打印，模型的原始输出不变：

```bash
python infer.py --adapter <adapter 目录> --check-time --reference-time 2026-12-17T10:30 --notice "大后天晚上9点开班会"
```

它只在有把握时纠正：原文只有一个明确日期而模型给了别的日期，或者“晚上9点”被写成 `09:00`。原文有多个日期，或者有“三天内”“每周”“周六、日”这类说法时，只提示用户确认。标题、地点等其他字段不会改动。

用 `python time_check.py --results-dir <结果目录>` 可以在 CPU 上复算效果。对本文 LoRA 的预测，时间全对的日程在 `test` 上从 123/127 增加到 125/127，在 `test_dates` 上从 137/140 增加到 140/140，没有改坏任何一条；在本目录全部 1,596 条标准答案上也没有误改。需要注意：

- **真实通知上没有提升**（16/19 不变），那里的错误不属于这两类。
- 规则是看过这些预测的错误之后写的，合成数据的时间说法又比较规整，所以上面的数字偏乐观。
- 第 7 节的所有指标都是模型的原始输出，没有使用这个校验。

+++

## 7. 典型结果

![Ling-3.0-tiny 通知转日程微调前后对比](../../../../resources/assets/notice-to-calendar-lora/comparison.png)

图中 Time EM 指“开始+结束时间都对”。完整数字如下（三种模式都使用带日期表的输入）：

| 指标 | test 零样本 | test 3-shot | test LoRA | real 零样本 | real 3-shot | real LoRA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON 合法率 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Event F1 | 0.992 | 0.981 | **1.000** | 0.927 | 0.905 | **1.000** |
| 负样本拒识率 | 0.913 | 0.826 | **1.000** | 0.571 | 0.429 | **1.000** |
| 开始+结束时间都对 | 0.291 | 0.591 | **0.969** | 0.316 | 0.579 | **0.842** |
| 无编造率 | 0.561 | 0.883 | **0.989** | 0.556 | 0.741 | **0.852** |
| 字段综合分 | 0.807 | 0.856 | **0.991** | 0.724 | 0.684 | **0.871** |
| 完全匹配率 | 0.247 | 0.433 | **0.933** | 0.192 | 0.115 | **0.346** |

test 为 150 条合成测试集（127 条日程、23 条负样本），real 为 26 条真实通知（19 条日程、7 条负样本）。按类别拆分 test 上的“开始+结束时间都对”：

| 类别 | 条数 | 零样本 | 3-shot | LoRA |
| :--- | ---: | ---: | ---: | ---: |
| 标准通知 | 45 | 0.333 | 0.667 | **0.978** |
| 截止类 | 30 | 0.200 | 0.433 | **1.000** |
| 边界场景 | 52 | 0.308 | 0.615 | **0.942** |

### 修复前后对照

以下样本 Base 3-shot 出错，LoRA 输出与真值完全一致（逐条结果见 [`results/predictions_*.jsonl`](results/)）：

| 样本 | 通知（节选） | Base 3-shot | LoRA |
| :--- | :--- | :--- | :--- |
| test-00009，基准日 2027-04-02 周五 | 操作系统实验考核定于下个星期四13:45-15:45在综合楼502进行 | 04-09（差一天） | 04-08T13:45 – 15:45 |
| test-00104，基准日 2026-12-25 周五 | 兹定于2月3日下午2点至3点30在学术交流中心A101举行运动会开幕式 | 01-02T14:00 – 14:30 | 2027-02-03T14:00 – 15:30（跨年） |
| test-00100，基准日 2026-11-01 周日 | 班会，时间是下礼拜一 晚上，地点在教三楼201 | 编造了钟点 `T20:00` | 只输出日期 2026-11-02 |
| test-00060，基准日 2026-12-03 周四 | 课程论文需在下周日 11:00前提交至学工系统 | 判为 `exam`，截止时间写进 `start_time` | `deadline`，`end_time` 为 12-13T11:00 |
| real-030（真实） | 明天没有课……考试前会统一告知大家16次课的时间 | 判为全天日程“无课” | `is_event: false` |
| real-016（真实） | 2025年12月份大学英语四六级证书已下发，请每班班长尽快到信息楼313签字领取 | 把“2025年12月”当作开始时间 | `is_event: false` |

### 结果分析

- **拒识和不编造的提升最稳定**：两组测试集上 LoRA 的负样本拒识率都是 1.000，test 上 `start_time`、`end_time`、`location` 该为 `null` 时全部输出了 `null`。Base 的典型错误，比如用通知的发送时间当开始时间、给“晚上”补一个钟点、把“线下专场”填成地点，微调后基本消失。
- **3-shot 帮助有限**：示例能教会格式和截止类的写法，时间指标比零样本高不少；但会把更多非日程消息当成日程（合成测试集上拒识率 0.826，低于零样本的 0.913），而且 prompt 长度增加到约 1,650 token。
- **剩余错误已经分散**：test 上 150 条里有 10 条不完全匹配。其中 4 条是时间错：“后天”多算了两天（test-00022）；`1.27` 被读成 12 月 27 日（test-00090）；改期通知里的“这周六”给成了下周六（test-00113）；晚上 9 点到十点半的结束时间少了一小时（test-00127）。另外 4 条是 `action_required`，2 条是 `title` 的措辞。逐条分析见 [`results/error_analysis.txt`](results/error_analysis.txt)。
- **真实通知上的完全匹配率只有 0.346**，主要原因不是时间：真实通知的标题和要求写法更自由，比如“港新读研某校区学长学姐案例专属分享会”，在 `title` 和 `action_required` 上很难逐字一致；`event_type` 在 lecture / other / activity 之间也有混淆。真实通知上还有 3 条编造了原文没有的结束时间或地点（real-002、real-024、real-027）。

### 三轮迭代：日期表和日期专项数据的效果

| 轮次 | 输入 | 训练数据 |
| :--- | :--- | ---: |
| run2 | 只有 `reference_time` 和 `notice_text` | 800 |
| run3（Release `v1.0`） | 加一行网格式日历：`本周 一04-19(今天) 二04-20 …；下周 …` | 800 |
| run4（Release `v1.1`，本文的结果） | 每天一行的日期表：`下周四=2027-04-29` | 800 + 240 |

run2 的剩余错误几乎都是相对日期差 ±1 / ±7 天；而 `reference_time` 本来就带星期几，说明错在“从今天数到周X”的推算上，所以 run3 加了日历。run3 剩下的错误多是在一行 14 格里取到了相邻的一格，“大后天”尤其容易错（训练集里只有 26 条），所以 run4 改成说法直接对应完整日期，并补了训练样本。

为了避免照着测试集调参，每一轮都事先定好只看验证集的采用规则（[`eval/compare_runs.py`](eval/compare_runs.py)），通过之后才跑测试集：

- run2 → run3：`val` 上 `time_both_em` 至少提升 0.03，且完全匹配率、负样本拒识率、无编造率都不下降超过 0.02。
- run3 → run4：`val_dates` 上 `time_both_em` 至少提升 0.05，`val` 上不低于 run3，另外三项的要求不变。

| 指标（LoRA） | val run2 | val run3 | val run4 | test run2 | test run3 | test run4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 开始+结束时间都对 | 0.800 | 0.871 | **0.953** | 0.661 | 0.756 | **0.969** |
| 完全匹配率 | 0.790 | 0.840 | **0.920** | 0.693 | 0.753 | **0.933** |
| 负样本拒识率 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 无编造率 | 0.970 | 0.978 | 0.978 | 0.989 | 0.989 | 0.989 |

test 上 `start_time` 日期错从 run2 的 30 条降到 run3 的 22 条，再到 run4 的 3 条。不过设计 run4 之前已经看过 run3 在 test 上的错误分析，所以另外准备了从未使用过的 `test_dates`，只在判定采用之后跑一次：

| 指标（LoRA） | val_dates run3 | val_dates run4 | test_dates run3 | test_dates run4 | real run3 | real run4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 开始+结束时间都对 | 0.793 | **0.964** | 0.743 | **0.979** | 0.684 | **0.842** |
| 完全匹配率 | 0.750 | **0.936** | 0.679 | **0.950** | **0.385** | 0.346 |
| 无编造率 | 0.988 | **0.994** | 0.943 | **0.994** | **0.926** | 0.852 |

`test_dates` 上时间出错的样本从 36 条降到 3 条，其中“大后天”从 20 条错 15 条降到错 1 条。需要说明的是：

- **真实通知上有两项变差**：完全匹配率少了 1 条样本，无编造率从 27 个空字段错 2 个变成错 4 个。样本太少，无法判断是波动还是追加的模板数据带来的副作用。
- **两处改动是一起训练的**，没有做消融，不能区分日期表和追加数据各自的贡献。
- `val_dates`、`test_dates` 和追加的训练样本出自同一个模板生成器（模板分组和日期区间不同），比真实通知简单，数字偏乐观。

各轮的验证集对比见 [`results/val_compare_run2_vs_run3.txt`](results/val_compare_run2_vs_run3.txt) 和 [`results/val_compare_run3_vs_run4.txt`](results/val_compare_run3_vs_run4.txt)，日期专项测试的逐条输出在 [`results/test_dates/`](results/test_dates/)。用 `--calendar` 和 `--extra-train` 可以复现每一轮的设置（`--extra-train` 后面不跟文件名表示不追加数据）：

```bash
# run2：不附日历，800 条训练数据
python train/train_lora.py --out-dir <run2> --calendar none --extra-train
# run3：一行网格式日历，800 条训练数据
python train/train_lora.py --out-dir <run3> --calendar grid --extra-train
# run4（默认）：每天一行的日期表，800 + 240 条训练数据
python train/train_lora.py --out-dir <run4>

python eval/run_inference.py --mode lora --adapter <run3>/adapter --splits val val_dates --calendar grid --out-dir <val_run3>
python eval/run_inference.py --mode lora --adapter <run4>/adapter --splits val val_dates --out-dir <val_run4>
python eval/evaluate.py --splits val val_dates --results-dir <val_run3>
python eval/evaluate.py --splits val val_dates --results-dir <val_run4>
python eval/compare_runs.py <val_run3> <val_run4> --date-split val_dates --names run3 run4
```

+++

## 8. 常见问题与进阶方向

### 默认 sdpa 下 MLA 层不是因果的（最严重的坑）

作者第一次训练时，loss 在第 25 步就降到了 0.0000，eval_loss 只有 1.7e-5，但生成时模型会复读前面字段的值，指标比 Base 还差。原因如下：

- MLA 层只调用 `eager_attention_forward`，因果性完全依赖传入的 4D mask（代码里写了 `is_causal=True`，但没有被读取）。
- 默认的 sdpa 实现会调用 `_prepare_4d_causal_attention_mask_for_sdpa`。它在 attention_mask 全 1 时返回 `None`（假定 SDPA 会自己处理因果），flash_attention_2 分支同样会把全 1 的 mask 变成 `None`。结果 6 个 MLA 层收到 `None`，变成了**双向注意力**。
- 训练时（teacher forcing）模型因此能直接看到下一个 token；推理时 prompt 的 prefill 也是双向的，Base 的评测结果同样受影响。
- 一个相关的现象：attention_mask 里含 0 时，批处理结果和逐条结果不一致，看起来像“填充污染了同批样本”。其实是反过来的：含 0 的 mask 会走构造因果 mask 的分支，全 1 的 mask 反而是双向的。

**修复**：所有脚本都用 `attn_implementation="eager"` 加载（[`model_utils.py`](model_utils.py) 中的 `load_base_model`），这时总会构造因果 4D mask。MLA 本来就只用 eager 计算，速度和显存基本不变；KDA 线性注意力是递推的，不受影响。加载后 `assert_causal` 会自检，不通过时直接报错。逐层排查时，层 0（KDA + 稠密 MLP）的差异恰好为 0，差异从第一个 MoE 层开始出现；sdpa 下从第一个 MLA 层（层 3）起明显变大。

### 其他环境问题

| 问题 | 处理方式 |
| :--- | :--- |
| 报错提示 `pip install fla` | pip 包名是 `flash-linear-attention`，`fla` 只是 import 名 |
| transformers 5.x 下报错 | 模型 remote code 依赖 5.x 中已移除的接口，需固定 `transformers==4.57.6`，并用 `revision` 固定模型代码版本 |
| fla 0.6.x 报 `PreTrainedConfig` 找不到 | 0.6.x 需要 transformers 5，必须限定 `<0.6`（实测 0.5.2），并和 transformers 一条命令装完 |
| 模型不接受 `token_type_ids` | 设置 `tokenizer.model_input_names = ["input_ids", "attention_mask"]` |
| 输出里出现思考过程 | chat template 默认开启 thinking，训练、评测、推理都要传 `enable_thinking=False` |
| 生成停不下来 | `generation_config.eos_token_id` 为 `None`，需显式设置 `eos_token_id = pad_token_id = 156895`（`<|role_end|>`） |
| 第一步特别慢 | fla 的 Triton kernel 首次调用要编译，训练和生成各需 1–5 分钟，测速前先预热 |
| batch > 1 时 loss 有 0.01–0.02 的浮动 | 这是 MoE / KDA 的 bf16 内核随 batch 组成不同而产生的数值差异，不是系统误差 |
| 为什么不用 TRL `SFTTrainer` | 该模型的 chat template 没有 `{% generation %}` 标记，`assistant_only_loss` 不可用；自行渲染 prompt/completion 更直接 |
| 显存不够 | 先改 `--bs 2 --grad-accum 8`；还不够可以改用 4-bit NF4 QLoRA（实测 bs=4、开梯度检查点时 9.5GB、4.18 s/条），评测时把 LoRA 挂回 BF16 底座 |

### 已知局限

- 合成数据中的事件名和地点是随机搭配的，两者不一定匹配，和真实通知的分布有差异。
- 合成负样本的放假通知素材里，端午假期的日期（6 月 19–21 日）恰好与一条真实放假通知（real-018）相同，这条真实样本的结果可能偏乐观。
- 真实测试集只有 26 条，来自同一所学校的少数几个群，不能代表所有学校的通知风格。
- 多事件通知、依赖上下文的通知、用教学周表示的日期（“17 周周六”）都不在任务范围内。
- 只做了逐条推理；批量推理前需要先验证结果与逐条推理一致。

### 进阶方向

- **提升真实通知上的表现**：剩余的差距主要在标题、要求的措辞和少量编造的字段上，可以补充更接近真实写法的训练样本；`time_check.py` 的规则也可以扩展到更多说法。
- **拆分 run4 的两处改动**：分别只用日期表、只加追加数据各训练一次，看各自的贡献。
- **消融实验**：在 LoRA 目标模块中加入 `shared_experts.(gate|up|down)_proj`，或者把 rank 提高到 32 / 48，看对日期推算是否有帮助。
- **部署**：`infer.py --merge` 会把 LoRA 合并进底座，之后可以导出给 vLLM 等推理框架使用（需先验证其结果与逐条 HF 推理一致）。

### AI 使用说明

本用例的代码（数据生成器、时间求解器、校验与评测脚本、训练和推理脚本）在 Claude Code 和 Gemini 的辅助下编写和调试；任务定义、schema、消歧约定和采用规则由 AI 辅助起草、作者确定。训练数据的自然语言改写通过 ZenMux 调用 Ling-3.0-flash（OpenAI 兼容接口），改写成功率约 92%，失败的样本回退为模板文本或丢弃。真实通知由作者收集；脚本完成初步脱敏、学校信息泛化并生成初版标签，作者逐条核对后定稿。150 条合成测试集由作者逐条人工复核。

几条有启发的经验：一是报错信息本身可能误导，比如提示安装的 `fla` 并不是正确的包名；二是“loss 降得很快”不一定是好事，第一次训练几十步就到 0.0000，最后定位到 sdpa 下的非因果注意力，此前以为的“批处理填充 bug”也是同一个原因；三是做因果性自检时不能要求差值严格为 0，MoE 的 bf16 计算本身就有噪声，需要先测出噪声基准再比较；四是迭代改进时先在验证集上用事先定好的规则判断是否采用，再跑测试集，避免照着测试集调参。
