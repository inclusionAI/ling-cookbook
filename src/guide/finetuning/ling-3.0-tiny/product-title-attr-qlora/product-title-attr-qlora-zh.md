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

- 感谢 [@startover666](https://github.com/startover666) 提供此微调用例。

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

# 中文商品标题 → 属性 JSON 抽取：用 Kaggle T4 QLoRA 微调 Ling-3.0-tiny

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
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/AReno"><img src="https://img.shields.io/badge/GitHub-AReno-181717?style=flat-square&logo=github" alt="AReno" /></a>
  </td>
</table>

<br><br>

+++

## 1. 这个任务会做什么

电商商品标题通常把品牌、型号、颜色、规格等属性混在营销词和分隔符中，例如 `16+512G`、`250mlx12盒`、`1.5P`。本教程将 `Ling-3.0-tiny` 微调为一个轻量的商品标题属性抽取组件：输入一条中文商品标题，输出一个字段固定、可直接被程序解析的严格 JSON 对象。

- 顶层固定字段：`category`、`brand`、`model`、`color`、`specs`；
- 覆盖 10 个常见品类：手机、笔记本电脑、耳机、运动鞋、羽绒服、口红、面霜、牛奶、坚果、空调；
- 每个品类有固定的 4~5 个 `specs` 键，标题中未出现的字段输出 `null`，不猜测、不编造；
- 训练强调规范化抽取：容量统一为 `GB`、屏幕尺寸统一为 `英寸`、鞋码统一为数字字符串、颜色统一为规范色名、型号统一空格与大小写、牛奶/坚果规格统一格式、空调匹数统一为 `匹` 等。

| 品类 | 固定 specs 键 |
| :--- | :--- |
| 手机 | 存储容量、运行内存、网络、屏幕尺寸 |
| 笔记本电脑 | 处理器、内存、存储、屏幕尺寸、显卡 |
| 耳机 | 佩戴方式、蓝牙版本、续航、降噪、防水等级 |
| 运动鞋 | 鞋码、鞋面材质、中底科技、适用场景 |
| 羽绒服 | 尺码、填充物、含绒量、充绒量、适用季节 |
| 口红 | 色号、质地、净含量、妆效 |
| 面霜 | 净含量、适用肤质、功效、质地、核心成分 |
| 牛奶 | 规格、类型、保质期、产地 |
| 坚果 | 规格、类型、口味、保质期 |
| 空调 | 匹数、能效等级、类型、适用面积 |

本教程使用 4-bit NF4 QLoRA 对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（总参数量 7.9B，单 token 激活 1.3B）进行监督微调，并在 400 条实体级隔离的独立测试集上对比微调前后的表现。

+++

## 2. 注意事项

- 本 Recipe 使用程序化合成的中文商品标题数据，适合用来学习「数据构造 → QLoRA 微调 → 自动化评测」的完整流程。合成数据的句式、品牌和规格分布有限，迁移到真实电商标题时仍建议补充真实标注数据再评估。
- 微调后的模型输出仍可能偶尔出现字段错误或多余文本。生产环境应在宿主侧使用 JSON Schema 校验、字段白名单与业务规则做兜底，不要只依赖模型输出。
- 未在标题中出现的属性一律输出 `null`。如果业务希望从图片或详情页补充属性，需要另行设计多模态/检索流程，本 Recipe 不包含这些内容。

+++

## 3. 模型与微调框架介绍

| 项目 | 说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) |
| 微调与量化框架 | `transformers` (`>=4.46.0,<5.0.0`) + `peft` + `bitsandbytes` (4-bit NF4) + `flash-linear-attention` |
| LoRA 配置 | `r=8, lora_alpha=16, lora_dropout=0.05`，作用于 `q_proj, k_proj, v_proj, o_proj` |
| 计算精度 | T4 (SM75) 自动使用 `float16`，L4 / A100 / RTX 40 系等 SM80+ 自动使用 `bfloat16` |
| 数据集与实测记录 | [`data/`](data/)（2000 条训练 / 250 条验证 / 400 条测试，10 品类均衡，实体级隔离）、[`results/eval_results.json`](results/eval_results.json) |

+++

## 4. 设备要求

本教程面向没有本地大显存显卡的读者，推荐在 Kaggle 免费 GPU（T4 x2）上运行。训练脚本默认设置 `CUDA_VISIBLE_DEVICES=0`，只使用一张 T4（约 16GB 显存），避免单进程跨两张卡切分模型带来的额外复杂度；由于本任务的完整序列（提示词 + JSON 目标）实测最长约 830 tokens，T4 默认使用 `--batch-size 2 --grad-accum 8` 以保证显存安全。L4 / RTX 4090 等 24GB 单卡可改为 `--batch-size 4 --grad-accum 4`。

| 项目 | 配置与说明 |
| :--- | :--- |
| 云端 GPU | Kaggle Notebook：Settings → Accelerator 选择 `GPU T4 x2`，打开 Internet |
| 训练峰值与耗时 | 见第 7 节 Kaggle T4 实测记录 |
| 本地 / 其他 GPU | 单卡 NVIDIA GPU，显存 ≥ 16GB；运行 `python train/train_qlora.py` 即可 |
| 依赖安装 | `pip install -r requirements.txt`；如升级了 `transformers`，请重启内核后再加载模型 |

执行后续步骤前，请先在终端进入本教程所在目录：

```bash
cd guide/finetuning/ling-3.0-tiny/product-title-attr-qlora
```

+++

## 5. 任务分析

### 5.1 输入与输出格式

训练、评测与推理阶段共用相同的系统提示词（定义在 [`data/build_dataset.py`](data/build_dataset.py) 的 `SYSTEM_PROMPT` 中）。以用户输入标题 `【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机` 为例，经原生 `<role>` 模板（关闭思考模式）渲染后，模型需要输出类似如下紧凑 JSON 与原生结束符 `<|role_end|>`：

```text
{"category":"手机","brand":"小米","model":"Redmi K80","color":"白色","specs":{"存储容量":"512GB","运行内存":"16GB","网络":"5G","屏幕尺寸":null}}<|role_end|>
```

数据文件中的每条 JSONL 样本包含 4 个字段：

```json
{"id":"train_00000","category":"手机","title":"...","output":{"category":"手机","brand":"小米","model":"Redmi K80","color":"白色","specs":{"存储容量":"512GB","运行内存":"16GB","网络":"5G","屏幕尺寸":null}}}
```

- `title`：输入给模型的商品标题；
- `output`：标准答案对象；训练时由脚本序列化为紧凑 JSON 字符串作为监督目标；
- `id` / `category`：样本编号和品类标签，便于分品类统计指标。

### 5.2 规范化规则示例

| 原始标题写法 | 规范化输出 |
| :--- | :--- |
| `16+512G` / `16G+512G` / `16GB+512GB` | 运行内存 `16GB`，存储容量 `512GB` |
| `1T` / `1TB` / `2T` | 存储 `1TB` / `2TB` |
| `6.67寸` / `6.7寸` | 屏幕尺寸 `6.67英寸` / `6.7英寸` |
| `42码` / `EU42` | 鞋码 `"42"` |
| `白` / `象牙白` / `米白` | 颜色 `白色` / `米色` |
| `rtx4060` / `RedmiK80` | 型号 `RTX 4060` / `Redmi K80` |
| `250mlx12盒` / `12盒*250ml` / `250ml*12` | 规格 `250ml*12盒` |
| `1.5P` / `1.5p` | 匹数 `1.5匹` |
| `新一级能效` / `一级能效` | 能效等级 `新一级` / `一级` |
| `30h` | 续航 `30小时` |
| `BT5.3` | 蓝牙版本 `蓝牙5.3` |
| `ipx4` | 防水等级 `IPX4` |
| `500克` / `1千克` | 规格 `500g` / `1kg` |

### 5.3 数据生成与防泄露

[`data/build_dataset.py`](data/build_dataset.py) 只依赖 Python 标准库，固定随机种子，可完全复现：

1. 为 10 个品类各采样一批「商品实体」（品类 + 品牌 + 型号 + 颜色 + specs 组合），按实体规范化 JSON 的 SHA1 哈希排序后切分为训练 / 验证 / 测试三组，三组实体集合严格不相交；
2. 训练集每个品类 200 条（来自 140 个实体，部分实体用不同标题模板/噪声渲染 2 条），验证集每品类 25 条（20 个实体），测试集每品类 40 条（40 个实体）；
3. 标题随机混入营销词、分隔符（空格 / `/` / `|`）、`【】` 前缀和同义写法，并按概率省略部分属性，使 `null` 输出也有充足监督；
4. 生成后自动校验三份 JSONL 的条数、每品类均衡性以及实体集合零交集，统计写入 `data/dataset_stats.json`。

当前数据集规模：

| 切分 | 样本数 | 实体数 | 每品类样本数 |
| :--- | ---: | ---: | ---: |
| 训练集 `train.jsonl` | 2000 | 1400 | 200 |
| 验证集 `val.jsonl` | 250 | 200 | 25 |
| 测试集 `test.jsonl` | 400 | 400 | 40 |

### 5.4 目录文件结构

```text
product-title-attr-qlora/
├── requirements.txt                 # Python 依赖声明
├── product-title-attr-qlora-zh.md   # 中文 Recipe 源码（由 scripts/compile_notebooks.py 编译）
├── product-title-attr-qlora.md      # 英文 Recipe 源码
├── data/
│   ├── build_dataset.py             # 合成数据生成器（10 品类、规范化规则、实体隔离切分）
│   ├── train.jsonl                  # 2000 条训练集
│   ├── val.jsonl                    # 250 条验证集
│   ├── test.jsonl                   # 400 条独立测试集
│   └── dataset_stats.json           # 数据统计与防泄露校验结果
├── train/
│   └── train_qlora.py               # 4-bit NF4 QLoRA 训练脚本（prompt loss mask、保存 adapter）
├── eval/
│   └── evaluate_attr.py             # 基座 vs 微调统一评测脚本（指标 + 逐样本预测 + 错误样例）
├── infer.py                         # 单条 / 批量标题推理演示脚本
└── results/
    └── eval_results.json            # Kaggle T4 真实训练后的评测报告
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/product-title-attr-qlora` 目录下执行。如果你在 Kaggle Notebook 中运行，可以按 6.6 节的说明把本目录复制或克隆到 `/kaggle/working` 后执行相同命令。

### 步骤 1：安装依赖

```{code-cell} ipython3
%%bash
pip install -r requirements.txt
```

`Ling-3.0-tiny` 的混合线性注意力层依赖 `flash-linear-attention`，同时要求 `transformers<5.0.0`。在 Kaggle 中安装后如果 `transformers` 版本发生变化，请点击菜单 `Run → Restart & clear cell outputs` 后重新运行后续单元。

+++

### 步骤 2：生成训练与评测数据集

```{code-cell} ipython3
%%bash
python data/build_dataset.py
```

运行后会在 `data/` 下生成 `train.jsonl`、`val.jsonl`、`test.jsonl` 和 `dataset_stats.json`，并打印切分条数与实体重叠校验结果：

```text
{"train": 2000, "val": 250, "test": 400} total= 2650 overlap= {'train_val': 0, 'train_test': 0, 'val_test': 0}
```

仓库中已提交同一份生成结果，因此也可以直接使用仓库内的 `data/*.jsonl`，无需重新生成。

+++

### 步骤 3：执行 QLoRA 微调

监督微调（SFT, Supervised Fine-Tuning）通过向模型提供「输入提示词 → 标准 JSON 回复」的配对示例，让模型学会字段结构、规范化规则和 `null` 语义。QLoRA（Quantized Low-Rank Adaptation）在 SFT 的基础上将 7.9B 基座模型量化为 4-bit 只读权重，仅在注意力层的线性投影旁挂载极少量可训练的低秩矩阵，从而在单张 16GB 的 T4 上完成微调。

训练时会对 prompt 部分做 loss mask：系统提示词、用户标题和 `<|role_end|>` 之前的 assistant 起始标记的 label 全部置为 `-100`，只有标准 JSON 和 `<|role_end|>` 参与交叉熵 loss，避免模型把容量浪费在学习复述提示词上。

```{code-cell} ipython3
%%bash
python train/train_qlora.py
```

脚本默认超参数如下，训练完成后 LoRA adapter 与 `train_summary.json` 保存在 `runs/ling/adapter`：

| 超参数 | 默认取值 |
| :--- | :--- |
| 量化方式 | 4-bit NF4 (`bnb_4bit_use_double_quant=True`)；T4 使用 `float16` 计算，SM80+ 使用 `bfloat16` |
| LoRA rank / alpha | `r=8`, `lora_alpha=16`, `lora_dropout=0.05` (`q_proj, k_proj, v_proj, o_proj`) |
| 批次大小 | `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`（有效批次 16） |
| 训练轮数与步数 | 3 epochs；2000 条训练样本，有效批次 16，共 375 步 |
| 学习率与调度器 | `2e-4`，cosine，warmup 10 步 |
| 最大序列长度 | `896`（实测完整序列 750~830 tokens，不会截断目标 JSON） |
| 优化器 | `paged_adamw_8bit` |

训练过程中每 10 步会打印一行训练日志，包含 `loss`、`grad_norm`、`learning_rate` 和 `epoch`：

- `loss`：模型预测 token 与标准 JSON 目标 token 之间的交叉熵误差，应随训练逐步下降；
- `grad_norm`：当前步的梯度范数，用来观察训练是否稳定；
- `learning_rate`：当前步学习率，先 warmup 到峰值 `2e-4`，再按 cosine 曲线衰减到 0；
- `epoch`：已经遍历训练集的轮数，`3.0` 表示 3 轮训练结束。

> 在 Kaggle 上如果使用 24GB 显存的单卡（如 L4 / RTX 4090），可以改为 `python train/train_qlora.py --batch-size 4 --grad-accum 4`，保持有效批次大小不变并加快训练。

+++

### 步骤 4：微调前后对比评测

[`eval/evaluate_attr.py`](eval/evaluate_attr.py) 在同一个 4-bit 量化底座上加载 LoRA adapter，先评测微调后的模型，再通过 `with model.disable_adapter():` 切回基座评测，保证 prompt、量化方式、批次和贪心解码参数完全一致。

```{code-cell} ipython3
%%bash
python eval/evaluate_attr.py --out results/eval_results.json
```

评测在 400 条独立测试集上计算以下指标，并写出汇总指标、逐样本预测、逐品类指标与少量错误样例：

| 指标 | 说明 |
| :--- | :--- |
| `json_valid_rate` | 输出在剥离 Markdown 代码块围栏后能被 `json.loads` 解析的比例 |
| `schema_valid_rate` | 顶层字段集合、品类合法性和 `specs` 固定键集合完全符合 schema 的比例 |
| `record_exact_match` | schema 合法且全部展开字段与标准答案一致的比例 |
| `field_micro_f1` | 将顶层 4 字段 + 品类 specs 字段展开后，对非空标准字段统计 TP/FN（预测错且非空另计 FP），标准为空而预测非空计 FP，汇总后计算 micro P/R/F1 |
| `field_macro_f1` | 先计算每条样本的 F1，再对所有样本取平均 |
| `per_category` | 10 个品类各自的 `record_exact_match`、`field_micro_f1` 等指标 |

> 400 条样本 × 2 次生成在 T4 上需要较长时间。快速冒烟调试可以先用 `--limit 20` 只评测前 20 条，确认流程无误后再去掉 `--limit` 运行完整评测。

+++

### 步骤 5：推理验证（可直接下载已训练权重）

训练好的 LoRA adapter、tokenizer、训练摘要与数据副本托管在公开 GitHub 仓库：[startover666/ling-3.0-tiny-product-title-attr-qlora-adapter](https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter)。不想重新训练 8 小时时，可以直接下载（单文件均 < 13 MB，普通 `git clone` 即可，无需 Git LFS）到 `adapter/` 目录后运行推理：

```{code-cell} ipython3
%%bash
git clone --depth 1 https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git adapter
python infer.py --adapter adapter --title "【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机"
```

如果你已经完成了步骤 3 的本地训练（输出目录为默认的 `runs/ling/adapter`），直接运行 `python infer.py` 即可（`--adapter` 默认就是 `runs/ling/adapter`）。不传 `--title` 时会运行 5 条覆盖不同品类的演示标题；传 `--base` 可只加载未微调的基座模型做对照：

```{code-cell} ipython3
%%bash
python infer.py --adapter adapter --base --title "伊利 全脂纯牛奶 250mlx12盒 整箱装 早餐奶 日期新鲜 新西兰奶源"
```

以下是本次 Kaggle T4 运行 `infer.py` 的真实输出样例：

```text
Mode: QLoRA | compute_dtype=torch.float16
Title: 【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机
JSON: {"category": "手机", "brand": "小米", "model": "Redmi K80", "color": "白色", "specs": {"存储容量": "512GB", "运行内存": "16GB", "网络": "5G", "屏幕尺寸": null}}

Title: 索尼 WH-1000XM5 头戴式 蓝牙5.3 ANC主动降噪 续航30h IPX4 黑色
JSON: {"category": "耳机", "brand": "索尼", "model": "WH-1000XM5", "color": "黑色", "specs": {"佩戴方式": "头戴式", "蓝牙版本": "蓝牙5.3", "续航": "30小时", "降噪": "主动降噪", "防水等级": "IPX4"}}
```

+++

### 步骤 6：在 Kaggle T4 x2 上完整复现

1. 打开 Kaggle，新建 Notebook；在右侧 `Settings` 中将 Accelerator 设为 `GPU T4 x2`，并打开 `Internet`。
2. 将本目录代码放到 Notebook 可写的工作目录中。若仓库已合入 `main`，可以直接 clone；否则可将本地目录压缩后通过 `Add Input → Upload` 作为 Kaggle Dataset 挂载，再把文件复制到 `/kaggle/working`。
3. 在第一个单元格中执行以下完整流程（如通过 Kaggle Dataset 挂载，请先把 `RECIPE_DIR` 改成右侧 Input 面板显示的实际路径，并先用 `cp -r` 拷贝到可写目录）：

```{code-cell} ipython3
%%bash
# 方式 A：仓库已包含本 Recipe 时，直接克隆并在可写目录运行
git clone --depth 1 https://github.com/inclusionAI/ling-cookbook.git /kaggle/working/ling-cookbook
cd /kaggle/working/ling-cookbook/guide/finetuning/ling-3.0-tiny/product-title-attr-qlora
# 方式 B（仓库未合入时）：把本目录上传为 Kaggle Dataset 后挂载
# 挂载路径取决于 Kaggle 环境，一般在 /kaggle/input/datasets/<用户名>/<数据集名> 或 /kaggle/input/<数据集名>，以右侧 Input 面板为准
# mkdir -p /kaggle/working/recipe && cp -r /kaggle/input/datasets/<用户名>/<数据集名>/. /kaggle/working/recipe/ && cd /kaggle/working/recipe
pip install -q -r requirements.txt
python data/build_dataset.py
python train/train_qlora.py --output-dir runs/ling/adapter
python eval/evaluate_attr.py --out results/eval_results.json
python infer.py
```

在 Kaggle 中建议把「安装依赖」「训练」「评测」「推理」分成独立单元格，方便在训练或评测完成后单独重跑。训练完成后，`runs/ling/adapter` 下的 `adapter_model.safetensors`、`adapter_config.json` 和 tokenizer 文件就是可分享的 LoRA adapter；`results/eval_results.json` 是评测报告；`runs/ling/adapter/train_summary.json` 记录了训练步数、峰值显存与耗时。

+++

## 7. 典型结果

### 真实 Kaggle T4 结果（2026-12-26）

- Adapter 权重、数据与训练摘要托管仓库：<https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter>
- 训练摘要 `train_summary.json`：<https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter/blob/main/train_summary.json>
- 400 条完整评测报告：仓库内 [`results/eval_results.json`](results/eval_results.json)（同步备份于 <https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter/blob/main/results/eval_results.json>）
- 训练与评测环境：Kaggle Notebook `NvidiaTeslaT4`（`float16`），400 条 test 全量评测均真实跑完

| Model | JSON valid | Schema valid | Record exact | Field micro F1 | Field macro F1 |
|---|---:|---:|---:|---:|---:|
| Ling-3.0-tiny base (no adapter) | 100.00% | 82.75% | 4.75% | 0.6570 | 0.6533 |
| Ling-3.0-tiny + QLoRA adapter | 100.00% | 100.00% | 91.25% | 0.9885 | 0.9882 |

**不重新训练直接复现评测**（下载公开 adapter 后，在装有 GPU 和依赖的环境运行）：

```bash
git clone --depth 1 https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git adapter
python eval/evaluate_attr.py --adapter adapter --out results/eval_results.json
python infer.py --adapter adapter
```

**训练配置（真实运行）**：`inclusionAI/Ling-3.0-tiny`，NF4 4-bit QLoRA（`r=8, alpha=16, dropout=0.05`, `q_proj/k_proj/v_proj/o_proj`），2000 train / 250 val，3 epochs，`batch_size=2`，`grad_accum=8`（有效 batch 16），`lr=2e-4`，`max_length=896`，`fp16`（Tesla T4）。

**训练摘要**（`train_summary.json`）：`train_loss=0.03340`，`eval_loss=0.002596`（epoch 3），`train_runtime=29967.6s`（约 8.32h），`global_step=375`，`trainable_params=2,064,384 / 4,192,735,776`，`peak_vram_allocated_gb=12.54`，`peak_vram_reserved_gb=13.22`。

**评测摘要**（`results/eval_results.json`，400 条，base + LoRA 各 1 次）：base `json_valid=100%` 但 `schema_valid=82.75%`、`record_exact=4.75%`；QLoRA 后 `schema_valid=100%`、`record_exact=91.25%`、`field_micro_f1=0.9885`。主要提升来自：强制 JSON 输出、固定 `specs` 键、品牌/型号/数值单位规范化与未提及字段补 `null`。

+++

## 8. AI 使用策略（AI Usage Policy）

- **AI 参与的部分**：本 Recipe 在 AI 编程助手协助下完成了仓库规范梳理（`src/` 单源 Markdown + `scripts/compile_notebooks.py` 单向编译）、10 品类属性 schema 与规范化规则设计、合成数据生成器编写、QLoRA 训练与评测脚本实现、纯 Python 指标自测以及 Kaggle T4 运行流程整理。AI 还协助检查了参考 Recipe 中的 4-bit 量化、prompt loss mask、`disable_adapter()` 前后对比等技术细节。
- **人工决策与把关**：场景选择、QLoRA 方案、数据规模（2000/250/400）、云端平台选择与最终是否提交 PR 均由人工决定；真实训练与评测必须在云端 GPU 上运行并把结果回填到仓库，不使用任何编造的指标。过程中遇到的主要问题是本地显存不足（RTX 4060 Laptop 8GB 无法加载 7.9B 基座）和模型下载/网络不稳定，因此采用「本地生成数据与自测 + 云端真实训练」的分工。
- **经验与反思**：AI 可以快速产出可运行的脚本，但容易在数据 schema、normalization 细节和评测口径上产生不一致，因此需要用固定随机种子、单元测试（`python eval/evaluate_attr.py --self-test`）、数据统计校验（实体零交集）和真实评测结果交叉验证；同时，合成数据带来的模板偏差也应在文档中如实说明。

+++

## 9. 扩展阅读和任务

### 关键概念速查

| 术语 | 在本 Recipe 中的含义 |
| :--- | :--- |
| JSONL | 每行一个独立 JSON 对象的文本文件，适合存放大模型微调样本；`train.jsonl` 等每个行都是一条样本。 |
| SFT（监督微调） | 用「输入 → 标准输出」配对数据训练模型，让基座模型学会特定任务的输出格式与规则。 |
| LoRA | 冻结基座权重，仅在部分线性层旁挂载低秩可训练矩阵，大幅减少可训练参数与显存。 |
| QLoRA / 4-bit NF4 | 把基座权重量化到 4-bit NF4 并冻结，再用 LoRA 微调；本教程使用 double quant 进一步节省显存。 |
| Prompt loss mask | 训练时把 prompt token 的 label 设为 `-100`，只对 assistant 目标 JSON 和结束符计算 loss。 |
| Epoch | 完整遍历一遍训练集的轮数；本教程训练 3 个 epoch。 |
| Exact Match | 整条记录完全匹配比例；本教程要求 schema 合法且所有字段与标准答案一致。 |
| Micro F1 / Macro F1 | Micro F1 汇总所有样本的字段级 TP/FP/FN 后计算；Macro F1 先算每条样本字段级 F1 再对样本平均。 |
| 数据泄露 | 同一商品实体同时出现在训练集和测试集会导致虚高指标；本教程按实体哈希分组切分并在生成时校验零交集。 |

### 扩展任务

- **扩展到更多品类**：在 [`data/build_dataset.py`](data/build_dataset.py) 中新增品类生成函数、`SPEC_KEYS` 和系统提示词中的品类规则，重新生成数据并训练，对比新增品类的泛化表现。
- **与基座做 OOD 对比**：可以在真实电商标题上人工标注一小批数据，或者按不同品牌/规格组合构造跨分布测试集，评估合成数据训练出的模型在真实表达上的迁移能力。
- **参数高效方案对比**：在 24GB 单卡上可以尝试 `--batch-size 8 --grad-accum 2`，或对比不同 LoRA rank（如 `r=4 / r=16`）对 exact match 与训练耗时的影响。
- **部署与推理加速**：训练完成后可将 LoRA adapter 合并或直接与 4-bit 基座一起使用 vLLM / llama.cpp 等工具部署，并在服务端增加 JSON Schema 校验与字段白名单。
