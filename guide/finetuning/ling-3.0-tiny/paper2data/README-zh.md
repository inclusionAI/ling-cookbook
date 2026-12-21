# Paper2Data：基于 Ling-3.0-tiny 的科研实验表格可追溯抽取

> 在 MLTables（15 篇留出测试论文、68 张 LaTeX 表格、1,840 条金标实验结果）上，基于单张 RTX 3090 对 `inclusionAI/Ling-3.0-tiny` 进行 BF16 Surgical MoE LoRA 微调，可将严格完整记录 micro-F1 在固定候选下从 **8.05%**（零样本）/ **10.21%**（两示例）提升至 **14.46%**（`+6.41 pp`，95% 配对论文 bootstrap 区间 `[+1.92, +14.37]`），并在独立 LaTeX 自动扫描＋正文片段下从 **6.70%** 提升至 **12.88%**（未四舍五入差值 `+6.17 pp`，95% 区间 `[+2.39, +12.31]`）。证据定位 F1 在固定候选下达 **94.27%**（全选基线 `90.58%`），在自动扫描下达 **83.45%**（全选基线 `75.46%`）。

- **交互式教程（由 `scripts/compile_notebooks.py` 编译生成）**：
  - 中文版：[`paper2data-zh.ipynb`](paper2data-zh.ipynb)（源码：`src/guide/finetuning/ling-3.0-tiny/paper2data/paper2data-zh.md`）
  - English：[`paper2data.ipynb`](paper2data.ipynb)（源码：`src/guide/finetuning/ling-3.0-tiny/paper2data/paper2data.md`）
- **英文简介**：[`README.md`](README.md)

## 1. 核心评测结果速览

| 组别（68 张表 / 1,840 金标） | 严格完整 F1 | 宽松完整 F1 | 论文宏严格 F1 | 定位 F1（全选基线） | 无结果表误报 | 严格 JSON+ID 通过 | 严格同 `bs=1` 平均耗时（20 题） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A（原生零样本 · 固定候选） | 8.05% | 8.45% | 11.51% | 88.45%（90.58%） | 17/17 | 97.69% | 6.15 s（15.41 GB） |
| B（原生两示例 · 固定候选） | 10.21% | 10.42% | 13.03% | 84.71%（90.58%） | 17/17 | 87.57% | 5.96 s（18.85 GB） |
| **C（微调 · 固定候选）** | **14.46%** | **16.01%** | **23.64%** | **94.27%**（90.58%） | **4/17** | **99.64%** | **4.34 s**（15.41 GB） |
| A（自动扫描＋正文片段） | 6.70% | 6.91% | 9.74% | 73.97%（75.46%） | 17/17 | 95.88% | — |
| **C（自动扫描＋正文片段）** | **12.88%** | **14.42%** | **21.02%** | **83.45%**（75.46%） | **4/17** | **99.36%** | — |

## 2. 快速运行

```bash
# 1. 安装锁定依赖（Linux + CUDA GPU，PyTorch 2.9+）
pip install -r requirements.txt
pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# 2. 运行 9 项确定性单元测试
python -m pytest tests -v

# 3. 对任意原始 LaTeX 表格执行零上下文抽取并回填原文坐标
python scripts/run_table.py \
  --tex-file examples/external_qlora_mmlu_ccby4.tex \
  --paper-id 2305.14314 --table-id 2305.14314_table2_mmlu \
  --model-dir /path/to/Ling-3.0-tiny \
  --adapter /path/to/checkpoint-epoch1 \
  --out-dir work_run/external_demo
```

## 3. `Ling-3.0-tiny` 关键注意点（`transformers==4.57.6`）

- **注意力实现**　为复现实验，使用 `attn_implementation="eager"`。在 `transformers==4.57.6` 的同前缀探针中，前缀末位的最大 logit 漂移从 `sdpa` 的 5.33 降至 0.203。两种模式均有非零漂移，残差来源尚未确定。
- 推理必须显式传 `eos_token_id=[156895, 156892]`、`pad_token_id=156892`；tokenizer 调用传 `return_token_type_ids=False`。
- 精确可训练参数占比（在 `FusedMoE` 打包 buffer 前统计）：`10,825,728 / 7,893,389,856` = **0.137%**（严格 0 路由专家/门控）。

## 4. 冻结 LoRA 权重校验值（约 43.4 MB，外部托管）

- `adapter_model.safetensors`：`b34843df6a05520300aea7731112857b3413874f9c36e315772303c9ac4eb477`
- `adapter_config.json`：`1349475b22cad053b2d8f9ddd403b194a6cb559ec4e23b32df71def3907edae7`
- 外部下载链接：[Paper2Data LoRA v2](https://github.com/yanzhi12/ling-cookbook/releases/download/paper2data-v2/Paper2Data-Adapter-v2-portable.zip)

## 5. 许可与透明度声明

- 配方源码：**MIT License**（见 `LICENSE`；`fused_moe_patch.py` 适配自 `ling-cookbook` 的 MIT 许可配方 `open-schema-tool-router`）。
- 外部演示表（`examples/external_qlora_mmlu_ccby4.tex`）：**CC-BY-4.0**（Dettmers 等，arXiv:2305.14314 Table 2）。
- 上游 MLTables（`bflashcp3f/schema-to-json@66e610d9`）：**GPL-3.0**——本配方不包含上游原始数据，运行时由用户本地拉取。
- 提示词重叠披露：`paper2data/prompts.py` 中 `UNITER w/o Pretraining → UNITER` 示例与测试论文 `2210.00044` 词汇重叠（各组该篇均为 `0.00%`；扣除后 14 篇仍保持 `C−A = +6.38 pp`、`C−B = +4.07 pp`）。完整脱敏结果见 [`results/public_eval_summary.json`](results/public_eval_summary.json)。
