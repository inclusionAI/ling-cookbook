<p align="right">
  <b>English</b> | <a href="README-zh.md">简体中文</a>
</p>

# Community-Contributed Fine-Tuning Recipes (`by-community`)

[Back to Repository Main Index](../../../../README.md#finetuning)

## Content and Execution Safety Notice

> [!IMPORTANT]
> All fine-tuning recipes, companion scripts, and externally hosted LoRA adapters or datasets in this directory (including `more-recipes/`) are contributed by community developers.
>
> Please review content safety and execution safety before using them:
> - Inspect all scripts, package dependencies, dataset contents, upstream data licenses, and external download URLs before downloading third-party weights/datasets or running code.
> - Always execute third-party training and evaluation scripts inside an isolated container, ephemeral cloud runtime, or restricted sandbox without access to sensitive credentials or production data.

---

## Community Fine-Tuning Recipes (`Ling-3.0-tiny`)

| Model | Device | Framework | Method | Recipe | Contributor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | 8× NVIDIA H20 (96GB) | AReno | LoRA (SFT) | [Full-Duplex Voice Dialogue (Turn-Taking)](full-duplex-turn-taking-lora/full-duplex-turn-taking-lora.ipynb) | [@Dayuxiaoshui](https://github.com/Dayuxiaoshui) |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Agent Tool-Calling Safety (Cloud QLoRA Fine-Tuning)](agent-tool-safety-qlora/agent-tool-safety-qlora.ipynb) | [@lostlight530](https://github.com/lostlight530) |
| Ling-3.0-tiny | Single GPU (≥ 16GB) Train / Mac MLX Infer | AReno | LoRA (SFT + JEV Decision Head) | [Agent Safety Gate (Allow / Ask / Deny Decision Model)](agent-safety-gate/agent-safety-gate.ipynb) | [@EricChan2028](https://github.com/EricChan2028) |
| Ling-3.0-tiny | Single NVIDIA A10 (24GB) | Transformers + PEFT | Native BF16 LoRA (SFT) | [Open-Schema Tool Router (BFCL Official Eval)](open-schema-tool-router/open-schema-tool-router.ipynb) | [@loulanrevo](https://github.com/loulanrevo) |
| Ling-3.0-tiny | Single NVIDIA RTX 4090 (24GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Traceable Dialogue Memory Update Engine](traceable-dialogue-memory/traceable-dialogue-memory.ipynb) | [@QuantumHW](https://github.com/QuantumHW) |
| Ling-3.0-tiny | Single NVIDIA A100 (40GB/80GB) or 2× RTX 5090 | Transformers + PEFT | Native BF16 LoRA (SFT + Recall-RLVR GRPO) | [Lossless Block-Pointer Agent Context Compression](agent-context-compressor/agent-context-compressor.ipynb) | [@Asterldz](https://github.com/Asterldz) |
| Ling-3.0-tiny | Single NVIDIA RTX 4090 / A10 (24GB) | Transformers + PEFT | Native BF16 LoRA (SFT) | [Scientific Claim Verification & Evidence Sentence Localization](scientific-claim-verifier/scientific-claim-verifier.ipynb) | [@yaodong-shen](https://github.com/yaodong-shen) |
| Ling-3.0-tiny | Free Kaggle / Colab T4 (16GB) Train / ≥ 8GB GPU Infer | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Python Traceback Root-Cause Diagnosis & Single-Line Repair](python-traceback-diagnosis/python-traceback-diagnosis.ipynb) | [@Zeyu66666](https://github.com/Zeyu66666) |
| Ling-3.0-tiny | Free Kaggle 2× T4 / Single Colab T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Long-Term Dialogue Memory Gain Critic (MemoryCritic)](memorycritic/memorycritic.ipynb) | [@huoyiit](https://github.com/huoyiit) |
| Ling-3.0-tiny | Single NVIDIA RTX 5070 Ti / T4 (16GB) | Transformers + PEFT + bitsandbytes | Last-Layer QLoRA (Single-Forward A/B Logit Decision) | [High-Throughput Relation Decision Model (Materials Measurement Linking)](mulms-measurement-linking/mulms-measurement-linking.ipynb) | [@0iostream](https://github.com/0iostream) |
| Ling-3.0-tiny | Single / 2× NVIDIA A100 (40GB) or ≥ 24GB GPU | Transformers + PEFT | Native BF16 Surgical MoE LoRA + Sandbox Verification | [Context-Aware Excel Formula Repair (Runtime + Silent Multi-Test)](excel-formula-repair-lora/excel-formula-repair-lora.ipynb) | [@zhiguang127](https://github.com/zhiguang127) |

---

## More Community Reference Recipes (`more-recipes/`)

Additional community fine-tuning examples preserved for hardware adaptation patterns, deterministic rule comparisons, baseline prompt diagnostics, and synthetic-vs-real dataset boundary analyses:

| Model | Device | Framework | Method | Reference Tutorial | Contributor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT | Native BF16 LoRA + 14-Day Date Lookup Table | [Chinese Notice-to-Calendar JSON Extraction](more-recipes/notice-to-calendar-lora/notice-to-calendar-lora.ipynb) | [@123456789532](https://github.com/123456789532) |
| Ling-3.0-tiny | Single RTX 4090 D (24GB) / Colab T4 | Transformers + PEFT + Packed NF4 Experts | Top-12-Layer QLoRA (vs. Deterministic Rule Baseline) | [Multi-Turn Optical Network Inspection Tool-Calling](more-recipes/optical-inspection-tool-lora/optical-inspection-tool-lora.ipynb) | [@ljh136123](https://github.com/ljh136123) |
| Ling-3.0-tiny | Free Kaggle / Colab T4 (16GB, SM75) | Transformers + PEFT + `torch_kda` | 4-bit QLoRA (Prompt Hygiene & Class-Imbalance Audit) | [Structured CVE Advisory Triage](more-recipes/cve-triage-qlora/cve-triage-qlora.ipynb) | [@DdaiIsyy](https://github.com/DdaiIsyy) |
| Ling-3.0-tiny | Free Kaggle / Colab T4 (16GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (In-Vocab vs. Unseen-Brand OOD Analysis) | [Chinese Product-Title Attribute Extraction](more-recipes/product-title-attr-qlora/product-title-attr-qlora.ipynb) | [@startover666](https://github.com/startover666) |
| Ling-3.0-tiny | Free Kaggle T4 (16GB) / Colab L4 | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (Query-Planner Heuristic & Dataset Critique) | [E-Commerce Multi-Turn RAG Query Planner](more-recipes/webshop-query-planner/webshop-query-planner.ipynb) | [@AaronYue77](https://github.com/AaronYue77) |

---

## Acknowledgements

Thanks to [@Dayuxiaoshui](https://github.com/Dayuxiaoshui), [@lostlight530](https://github.com/lostlight530), [@EricChan2028](https://github.com/EricChan2028), [@loulanrevo](https://github.com/loulanrevo), [@QuantumHW](https://github.com/QuantumHW), [@Asterldz](https://github.com/Asterldz), [@yaodong-shen](https://github.com/yaodong-shen), [@Zeyu66666](https://github.com/Zeyu66666), [@huoyiit](https://github.com/huoyiit), [@0iostream](https://github.com/0iostream), [@zhiguang127](https://github.com/zhiguang127), [@123456789532](https://github.com/123456789532), [@ljh136123](https://github.com/ljh136123), [@DdaiIsyy](https://github.com/DdaiIsyy), [@startover666](https://github.com/startover666), and [@AaronYue77](https://github.com/AaronYue77) for contributing these fine-tuning recipes to the Ling community.
