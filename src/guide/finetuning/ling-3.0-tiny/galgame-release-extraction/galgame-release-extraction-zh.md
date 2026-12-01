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

# 用 Ling-3.0-tiny 抽取 Galgame 发售公告

输入一条中文或日文发售公告，输出按平台、地区、语言和版型拆分的发行事件。事件保留原日期、当前日期、状态、日期精度和原文引句。公开任务包含发售、延期、照常、日期待定、无发售事件和正文不足。

推理输入采用 JSONL。每行包含唯一的 `id`、格式为 `YYYY-MM-DD` 的 `published_at` 和 `text`。训练和评分还需要 `expected`，对象包含 `status` 与 `events`。完整字段约定由 [评分器](score.py) 与模型提示词共用。

## 数据与环境

数据由自写的虚构公告构成，使用 500 条训练、60 条开发、60 条常规测试和 60 条难例。各划分的作品名和句式家族独立，难例将试玩或预约等日期与发售信息放在同一条公告中。公开数据通过 [生成器](build_dataset.py) 重建，样例位于 [data/](data/)，生成和划分使用 seed 42。真实周报资料单独在本机验证。

在 Linux 单张支持 BF16 的 NVIDIA GPU 上运行。实验使用 Python 3.11.15、PyTorch 2.9.1+cu128 和 RTX 5880 Ada 48 GB。先安装依赖并下载固定 revision 的模型文件。[官方模型](https://huggingface.co/inclusionAI/Ling-3.0-tiny)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('inclusionAI/Ling-3.0-tiny', revision='9a98e35fe1c9ee255f78dd64771c7ae15a799481', local_dir='model', allow_patterns=['*.json','*.jinja','*.py','*.safetensors'])"
```

本实验用 `flash-linear-attention 0.4.2`。同机的 0.4.1 前向出现 NaN，0.4.2 下基座可正常生成。[训练配置](train-config.json) 使用 eager 注意力、NF4 双重量化和 BF16 计算，关闭 thinking，只对回答与结束 token 计算损失。正式运行耗时约 16.3 分钟，CUDA 峰值分配约 19.7 GiB，峰值保留约 21.5 GiB。

## 训练与推理

```bash
python build_dataset.py --output data --seed 42
python score.py data/train.jsonl
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python recipe.py train --model model --data data/train.jsonl --output runs/galgame-adapter --steps 160 --batch-size 4 --rank 8 --lr 0.0002 --max-length 768 --seed 42
```

本地模型目录可直接传给 `--model` 和 `--adapter`。这两个参数也接受 Hugging Face 仓库 ID。联网环境下默认允许从 Hub 获取文件，离线时可添加 `--local-files-only` 或沿用上面的离线环境变量。

推理可直接加载 PEFT adapter。开发集第 5 条包含体验版公开、Windows 版改期和繁体中文版待定。参考答案有两条正式发售事件，Windows 版由 2026-12-08 改到 2027-03-21，繁中版为 `tbd` 且日期为 `null`。

```bash
mkdir -p rerun
sed -n '5p' data/dev.jsonl > rerun/example-input.jsonl
python recipe.py infer --model model --data rerun/example-input.jsonl --batch-size 1 --adapter runs/galgame-adapter --output rerun/example.jsonl
```

v2 资产包含训练好的 LoRA adapter、公开数据和评测结果。把 ZIP 保存到当前目录，校验 SHA-256 后再解压。使用已训练权重时，把上述推理命令中的参数设为 `--adapter runs/galgame-release-v2/adapter`。[下载 v2 资产包](https://github.com/kasumi-ppp/ling-galgame-release-assets/releases/download/v2.0.0/ling-galgame-release-v2-assets.zip) · [文件校验清单](asset-manifest.json)

```bash
bundle=ling-galgame-release-v2-assets.zip
printf '%s  %s\n' '22a218791600077750d5717c0a9e54e0ea64dcae3f83f3c636fdb58d6262b185' "$bundle" | sha256sum -c - &&
  python -m zipfile -e "$bundle" runs/galgame-release-v2
```

## 复算公开结果

事件 F1 按平台、地区、语言、版型、状态、新旧日期、日期精度等字段做微平均精确匹配。整条匹配还要求公告状态和事件集合同时正确。引句是否出现于原文单独统计。格式不合规的输出按空事件计入召回损失，同时单列计数。

| 自写公开测试 | 样本数 | 事件 F1（基座 → LoRA） | 整条匹配（基座 → LoRA） |
| --- | ---: | ---: | ---: |
| 常规集 | 60 | 0.000 → 0.849 | 6 → 50 |
| 难例集 | 60 | 0.000 → 0.632 | 6 → 33 |
| 合计 | 120 | 0.000 → 0.736 | 12 → 83 |

基座给出 8 条符合格式的事件，其中 0 条与标签完全匹配。LoRA 给出 112 条，其中 81 条完全匹配。将已知发售日期挂到错误版本的事件从 5 条降到 3 条。微调后，30 个未给出新日期的版本中有 3 个被填上具体日期，12 条无发售公告中有 5 条误报。输出格式不合规从 4/120 增至 9/120。训练集中的负例仅使用一条中文句式和一条日文句式，真实周报误报另行报告。[完整指标](results/public-summary.json) · [训练记录](results/training.json)

旧的左填充批次评测中，基座有 114 条直接判为无发售。逐条重跑后降至 105 条，120 条基座原始输出中有 87 条改变。表格与随附的预测均使用逐条重跑结果。

在本 Notebook 所在目录用 Python 3.10+ 执行以下单元。评分器在 CPU 上读取已保存的预测，输出各测试集的结果，以及合并 120 条公告后的总成绩。

```{code-cell} ipython3
from score import evaluate, read_rows

for label, splits in (
    ("test-id", ("test-id",)),
    ("test-hard", ("test-hard",)),
    ("pooled", ("test-id", "test-hard")),
):
    gold = [row for split in splits for row in read_rows(f"data/{split}.jsonl")]
    for run in ("base", "lora"):
        predictions = [row for split in splits for row in read_rows(f"results/{split}-{run}.jsonl")]
        result = evaluate(gold, predictions)
        print(f"{label} {run}: event F1 {result['event_f1']:.3f}, exact {result['exact_cases']}/{len(gold)}")
```

在同一 Linux 环境中重新生成正式公开预测。基座和 LoRA 均使用同一个 NF4 基座、贪心解码和相同提示词，逐条推理。固定版本的 KDA 实现会清空传入的注意力掩码，因此混合长度批次中的左填充会进入卷积与递归路径。[固定版本模型实现](https://huggingface.co/inclusionAI/Ling-3.0-tiny/blob/9a98e35fe1c9ee255f78dd64771c7ae15a799481/modeling_bailing_moe_v3.py#L785)

```bash
mkdir -p rerun
cat data/test-id.jsonl data/test-hard.jsonl > rerun/test-all.jsonl
python recipe.py infer --model model --data rerun/test-all.jsonl --batch-size 1 --output rerun/all-base.jsonl
python recipe.py infer --model model --data rerun/test-all.jsonl --batch-size 1 --adapter runs/galgame-adapter --output rerun/all-lora.jsonl
python score.py rerun/test-all.jsonl rerun/all-base.jsonl
python score.py rerun/test-all.jsonl rerun/all-lora.jsonl
```

### 失败样例｜模型把试玩公开日填成正式发售日

公开自写难例集中的 `test-hard-0024`，公告发布日期为 `2026-11-10`。第三列展示本轮单样本评测保存的 LoRA 输出，JSON 按字段换行。[公告及标准答案](data/test-hard.jsonl) · [冻结预测](results/test-hard-lora.jsonl)

| 原公告 | 标准答案 | 模型实际输出（LoRA） |
| --- | --- | --- |
| 『雪凪の旋律』お問い合わせの多い件について<br>体験版の公開日は2027年6月14日です。<br>他言語の発売日とは別に、繁体字中国語版の日取りは公表していません。 | <code>{</code><br><code>&#160;&#160;"status": "extracted",</code><br><code>&#160;&#160;"events": [</code><br><code>&#160;&#160;&#160;&#160;{</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"game": "雪凪の旋律",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"platform": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"region": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"language": "zh-Hant",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"edition": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"state": "tbd",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"old_date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"precision": "unknown",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"evidence": "他言語の発売日とは別に、繁体字中国語版の日取りは公表していません。"</code><br><code>&#160;&#160;&#160;&#160;}</code><br><code>&#160;&#160;]</code><br><code>}</code> | <code>{</code><br><code>&#160;&#160;"status": "extracted",</code><br><code>&#160;&#160;"events": [</code><br><code>&#160;&#160;&#160;&#160;{</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"game": "雪凪の旋律",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"platform": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"region": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"language": "zh-Hant",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"edition": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"state": "unchanged",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"old_date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"date": "2027-06-14",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"precision": "day",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"evidence": "体験版の公開日は2027年6月14日です。"</code><br><code>&#160;&#160;&#160;&#160;},</code><br><code>&#160;&#160;&#160;&#160;{</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"game": "雪凪の旋律",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"platform": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"region": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"language": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"edition": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"state": "tbd",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"old_date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"precision": "unknown",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"evidence": "他言語の発売日とは別に、繁体字中国語版の日取りは公表していません。"</code><br><code>&#160;&#160;&#160;&#160;}</code><br><code>&#160;&#160;]</code><br><code>}</code> |

公告中的 **2027-06-14** 是体验版公开日，繁体中文版的正式发售日尚未公布。模型把试玩日期填进繁体中文版的发售事件，将状态写成 `unchanged`，又生成了一条语言为 `null` 的待定事件。评分器记为 **1 次给未定日期的版本填入具体日期，0 条事件精确匹配**。

## 本机 GGUF 验证

本机验证使用同一个官方 Q4_K_M GGUF 和同一版 llama.cpp 生成两套输出。b12809 的 BailingMoE3 KDA 图用直接矩阵乘法计算目标投影，直接挂载 LoRA 时，开发集 20 条输出与原版逐字相同。因此先将 adapter 转为 F16 GGUF，并分别在权重上以 scale 0 和 1 进行合并。两套模型对同一组目标投影使用 F16，其余张量逐字节保留。

```bash
python /path/to/llama.cpp/convert_lora_to_gguf.py --base model --outtype f16 --outfile adapter-f16.gguf runs/galgame-adapter
export PYTHONPATH=/path/to/llama.cpp/gguf-py
python merge_gguf_lora.py Ling-3.0-tiny-Q4_K_M.gguf adapter-f16.gguf matched-base.gguf --scale 0
python merge_gguf_lora.py Ling-3.0-tiny-Q4_K_M.gguf adapter-f16.gguf matched-lora.gguf --scale 1
```

依次使用两套模型启动 `llama-server -m <merged-model.gguf> --host 127.0.0.1 --port 28087 --alias ling-compare -ngl 99 -c 4096 -np 1 --jinja`。每次运行同一个输入文件，结果存到对应的新路径。

```bash
python infer_gguf.py --data examples/three-versions.jsonl --model ling-compare --output rerun/local-predictions.jsonl
```

[三版公告示例](examples/three-versions.jsonl) 同时包含试玩日期、Steam 版延期、日语版照常及简中版待定。实测微调后的 GGUF 正确抽取 3/3 条发售事件，简中版日期保持 `null`。基座输出无法解析为 JSON。这个单条示例单独计分。

真实周报在 Windows RTX 4080 Laptop 12 GB 上检查。22 条样本采用可直接核对的规则标签，包含 7 条发售公告、5 条需查看配图的公告和 10 条无发售新闻。事件 F1 从 0.00 到 0.52，整条匹配从 2/22 到 7/22，无发售新闻误报从 2/10 增至 7/10。真实日期待定及延期仍需另行验证。原文、标签和逐条输出保存在本机。[官方 Q4_K_M](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF/tree/01b850e29ed5b44e2b810160ff980a9bb353296f) · [llama.cpp b12809](https://github.com/ggml-org/llama.cpp/releases/tag/b12809)

## AI 使用说明

AI 协助编写自写公告模板、代码和评分检查，并根据运行日志定位 Linux 算子和 Windows 导出兼容性问题。生成器、评分器和运行命令随文档提供。结果以实际生成记录和独立复算为准。
