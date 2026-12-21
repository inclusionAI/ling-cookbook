# Paper2Data: Traceable Scientific Table Extraction with Ling-3.0-tiny

> On MLTables (15 held-out test papers, 68 LaTeX tables, 1,840 gold experimental results), single-GPU BF16 Surgical MoE LoRA fine-tuning of `inclusionAI/Ling-3.0-tiny` raises strict full-record micro-F1 from **8.05%** (zero-shot) and **10.21%** (two-shot) to **14.46%** under fixed candidates (`+6.41 pp`, 95% paired paper bootstrap CI `[+1.92, +14.37]`), and from **6.70%** to **12.88%** (`+6.17 pp` unrounded, CI `[+2.39, +12.31]`) under standalone LaTeX auto-scanning with paper excerpts. Evidence localization F1 reaches **94.27%** (vs. `90.58%` always-all baseline) under fixed candidates and **83.45%** (vs. `75.46%` always-all) under auto-scanning.

- **Interactive Tutorials (compiled by `scripts/compile_notebooks.py`)**:
  - English: [`paper2data.ipynb`](paper2data.ipynb) (source: `src/guide/finetuning/ling-3.0-tiny/paper2data/paper2data.md`)
  - 中文: [`paper2data-zh.ipynb`](paper2data-zh.ipynb) (source: `src/guide/finetuning/ling-3.0-tiny/paper2data/paper2data-zh.md`)
- **Overview**: [`README-zh.md`](README-zh.md) (中文版简介)

## 1. Quick Results Summary

| Arm (68 test tables / 1,840 golds) | Strict Full F1 | Relaxed Full F1 | Paper-Macro Strict F1 | Loc F1 (Always-All) | Zero-Gold w/ FP | Strict JSON+ID Pass | Matched `bs=1` Mean Latency (20 reqs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A (Base Zero-Shot · Fixed) | 8.05% | 8.45% | 11.51% | 88.45% (90.58%) | 17/17 | 97.69% | 6.15 s (15.41 GB) |
| B (Base Two-Shot · Fixed) | 10.21% | 10.42% | 13.03% | 84.71% (90.58%) | 17/17 | 87.57% | 5.96 s (18.85 GB) |
| **C (LoRA · Fixed)** | **14.46%** | **16.01%** | **23.64%** | **94.27%** (90.58%) | **4/17** | **99.64%** | **4.34 s** (15.41 GB) |
| A (Auto-Scan + Excerpt) | 6.70% | 6.91% | 9.74% | 73.97% (75.46%) | 17/17 | 95.88% | — |
| **C (Auto-Scan + Excerpt)** | **12.88%** | **14.42%** | **21.02%** | **83.45%** (75.46%) | **4/17** | **99.36%** | — |

## 2. Quickstart

```bash
# 1. Install pinned dependencies (Linux + CUDA GPU, PyTorch 2.9+)
pip install -r requirements.txt
pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# 2. Run 9 deterministic unit tests
python -m pytest tests -v

# 3. Extract from any raw LaTeX table (zero context required)
python scripts/run_table.py \
  --tex-file examples/external_qlora_mmlu_ccby4.tex \
  --paper-id 2305.14314 --table-id 2305.14314_table2_mmlu \
  --model-dir /path/to/Ling-3.0-tiny \
  --adapter /path/to/checkpoint-epoch1 \
  --out-dir work_run/external_demo
```

## 3. Critical `Ling-3.0-tiny` Notes (`transformers==4.57.6`)

- **Attention implementation.** Use `attn_implementation="eager"` for this recipe. With `transformers==4.57.6`, changing the suffix reduced the final prefix position’s maximum logit drift from 5.33 under `sdpa` to 0.203 under `eager`. Both modes showed nonzero drift. Its residual cause remains unverified.
- Always pass `eos_token_id=[156895, 156892]` and `pad_token_id=156892` to `generate()`, and `return_token_type_ids=False` to tokenizer calls.
- Exact trainable parameter count (pre-`FusedMoE`): `10,825,728` / `7,893,389,856` = **0.137%** (`0` routed experts/gates).

## 4. Frozen Adapter Checksums (~43.4 MB, External Hosting)

- `adapter_model.safetensors`: `b34843df6a05520300aea7731112857b3413874f9c36e315772303c9ac4eb477`
- `adapter_config.json`: `1349475b22cad053b2d8f9ddd403b194a6cb559ec4e23b32df71def3907edae7`
- External download URL: [Paper2Data LoRA v2](https://github.com/yanzhi12/ling-cookbook/releases/download/paper2data-v2/Paper2Data-Adapter-v2-portable.zip)

## 5. Licenses & Transparency

- Recipe code: **MIT License** (`LICENSE`; `fused_moe_patch.py` adapted from `ling-cookbook`'s MIT-licensed `open-schema-tool-router`).
- External demo table (`examples/external_qlora_mmlu_ccby4.tex`): **CC-BY-4.0** (Dettmers et al., arXiv:2305.14314 Table 2).
- Upstream MLTables (`bflashcp3f/schema-to-json@66e610d9`): **GPL-3.0** — NOT redistributed here; users fetch it locally.
- Prompt overlap disclosed: `paper2data/prompts.py` mentions `UNITER w/o Pretraining → UNITER`, which overlaps test paper `2210.00044` (all arms score `0.00%` on it; 14-paper sensitivity margins remain `+6.38 pp` vs. A and `+4.07 pp` vs. B). Full sanitized results live in [`results/public_eval_summary.json`](results/public_eval_summary.json).
