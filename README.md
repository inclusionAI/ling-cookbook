<p align="right">
  <b>English</b> | <a href="README-zh.md">简体中文</a>
</p>

# Ling Cookbook

> Ling Cookbook provides deployment recipes and practical engineering examples for the Ling model family. Work in progress.

---

## Resources & Community

- **Official Website**: [ant-ling.com](https://www.ant-ling.com/)
- **Hugging Face**: [inclusionAI](https://huggingface.co/inclusionAI)
- **ModelScope**: [inclusionAI](https://www.modelscope.cn/organization/inclusionAI)
- **GitHub**: [inclusionAI/ling-cookbook](https://github.com/inclusionAI/ling-cookbook)
- **Discord**: [Ling Community](https://discord.com/invite/GNaQc8WC5T)
- **X (Twitter)**: [@AntLingAGI](https://x.com/AntLingAGI)

---

## Table of Contents

### Local Deployment (`guide/local-deploy/`)

Recipes for deploying Ling models for local inference across consumer and workstation hardware.

#### Ling-3.0-flash

<p align="right">
  <b>English</b> | <a href="README-zh.md#ling-30-flash">简体中文</a>
</p>

| Model | Device | Framework | Quant | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-flash | Single NVIDIA DGX Spark | SGLang | MXFP4 (Speed Optimized) | [Recipe: SGLang MXFP4 Humming Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-humming.ipynb) |
| Ling-3.0-flash | Single NVIDIA DGX Spark | SGLang | MXFP4 | [Recipe: SGLang MXFP4 Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4.ipynb) |
| Ling-3.0-flash | Single NVIDIA DGX Spark | SGLang | INT4 | [Recipe: SGLang INT4 Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-int4.ipynb) |
| Ling-3.0-flash | Single NVIDIA DGX Spark | vLLM | FP4 | [Recipe: vLLM FP4 Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-vllm-ling-3-flash-fp4.ipynb) |
| Ling-3.0-flash | Single NVIDIA DGX Spark | vLLM | INT4 | [Recipe: vLLM INT4 Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-vllm-ling-3-flash-int4.ipynb) |
| Ling-3.0-flash | Single NVIDIA DGX Spark | llama.cpp | GGUF (Q6_K / Q4_K) | [Recipe: llama.cpp GGUF Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-llamacpp-ling-3-flash-q4-gguf.ipynb) |

#### Ling-3.0-flash-VL

<p align="right">
  <b>English</b> | <a href="README-zh.md#ling-30-flash-vl">简体中文</a>
</p>

| Model | Device | Framework | Quant | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-flash-VL | Single NVIDIA DGX Spark | SGLang | INT4 | [Recipe: SGLang INT4 Deployment Guide](guide/local-deploy/ling-3.0-flash-vl/dgx-spark-sglang-ling-3-flash-vl-int4.ipynb) |
| Ling-3.0-flash-VL | Single NVIDIA DGX Spark | vLLM | INT4 | [Recipe: vLLM INT4 Deployment Guide](guide/local-deploy/ling-3.0-flash-vl/dgx-spark-vllm-ling-3-flash-vl-int4.ipynb) |
| Ling-3.0-flash-VL | Single NVIDIA DGX Spark | llama.cpp | GGUF (Q4_K_M) | [Recipe: llama.cpp GGUF Deployment Guide](guide/local-deploy/ling-3.0-flash-vl/dgx-spark-llamacpp-ling-3-flash-vl-q4-gguf.ipynb) |

#### Ling-3.0-flash-Fin

<p align="right">
  <b>English</b> | <a href="README-zh.md#ling-30-flash-fin">简体中文</a>
</p>

| Model | Device | Framework | Quant | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-flash-Fin | Single NVIDIA DGX Spark | SGLang | MXFP4 (Speed Optimized) | [Recipe: SGLang MXFP4 Humming Optimization Deployment Guide](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-sglang-ling-3-flash-fin-mxfp4-humming.ipynb) |
| Ling-3.0-flash-Fin | Single NVIDIA DGX Spark | SGLang | MXFP4 | [Recipe: SGLang MXFP4 Deployment Guide](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-sglang-ling-3-flash-fin-mxfp4.ipynb) |
| Ling-3.0-flash-Fin | Single NVIDIA DGX Spark | vLLM | FP4 | [Recipe: vLLM FP4 Deployment Guide](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-vllm-ling-3-flash-fin-fp4.ipynb) |
| Ling-3.0-flash-Fin | Single NVIDIA DGX Spark | llama.cpp | GGUF (Q4_K_M) | [Recipe: llama.cpp GGUF Deployment Guide](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-llamacpp-ling-3-flash-fin-q4-gguf.ipynb) |

#### Ling-3.0-tiny

<p align="right">
  <b>English</b> | <a href="README-zh.md#ling-30-tiny">简体中文</a>
</p>

| Model | Device | Framework | Quant | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Single NVIDIA DGX Spark | llama.cpp | BF16 (GGUF) | [Recipe: llama.cpp BF16 Deployment Guide](guide/local-deploy/ling-3.0-tiny/dgx-spark-llamacpp-ling-3-tiny-bf16-gguf.ipynb) |
| Ling-3.0-tiny | Single NVIDIA DGX Spark | SGLang | BF16 | [Recipe: SGLang BF16 Deployment Guide](guide/local-deploy/ling-3.0-tiny/dgx-spark-sglang-ling-3-tiny-bf16.ipynb) |
| Ling-3.0-tiny | Single NVIDIA DGX Spark | vLLM | BF16 | [Recipe: vLLM BF16 Deployment Guide](guide/local-deploy/ling-3.0-tiny/dgx-spark-vllm-ling-3-tiny-bf16.ipynb) |
| Ling-3.0-tiny | Apple Silicon Mac | Ollama | INT4 / FP8 / BF16 | [Recipe: Ollama On-Device Deployment Guide](guide/local-deploy/ling-3.0-tiny/mac-ollama-ling-3-tiny.ipynb) |
| Ling-3.0-tiny | Apple Silicon Mac | llama.cpp | BF16 / Q8_0 / Q4_K_M (GGUF) | [Recipe: llama.cpp Metal On-Device Deployment Guide](guide/local-deploy/ling-3.0-tiny/mac-llamacpp-ling-3-tiny.ipynb) |
| Ling-3.0-tiny | Apple Silicon Mac | MLX | BF16 / MXFP8 / 4-bit | [Recipe: MLX-LM On-Device Deployment Guide](guide/local-deploy/ling-3.0-tiny/mac-mlx-ling-3-tiny.ipynb) |

<a id="ming-30-speech"></a>
#### Ming-3.0 Speech

<p align="right">
  <b>English</b> | <a href="README-zh.md#ming-30-speech">简体中文</a>
</p>

| Model | Device | Framework | Quant | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ming-3.0-tts (tiny / 0.5B) | Apple Silicon Mac | MLX-Audio | BF16 / 8-bit / 4-bit | [Recipe: MLX-Audio On-Device Deployment Guide](guide/local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb) |
| Ming-3.0-audio-tiny | Apple Silicon Mac | MLX-Audio | BF16 / 8-bit / 4-bit | [Recipe: MLX-Audio On-Device Deployment Guide](guide/local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny.ipynb) |
| Ming-3.0-asr-tiny | Apple Silicon Mac | MLX-Audio | BF16 / 8-bit / 4-bit | [Recipe: MLX-Audio On-Device Deployment Guide](guide/local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny.ipynb) |

<a id="model-usage"></a>
### Model Usage & Prompting Guides (`guide/model-usage/`)

Hardware-agnostic prompting patterns, parameter and channel selection, long-form workflows, and empirically verified do's and don'ts.

<p align="right">
  <b>English</b> | <a href="README-zh.md#model-usage">简体中文</a>
</p>

| Model / Family | Topic | Applicable Tasks | Info |
| :--- | :--- | :--- | :--- |
| Ming-3.0-tts-tiny (7.9B) | Usage & Prompting Guide | Voice & prosody control, reference audio spec, batch voice crafting, paralinguistic tags, cross-lingual cloning, long-form synthesis | [Guide: Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide](guide/model-usage/ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb) |
| Ming-3.0-tts-0.5B | Usage & Prompting Guide | Emotion control, reference audio & cross-model voice transfer, paralinguistic tags, auto-chunked long-form cloning | [Guide: Ming-3.0-tts-0.5B Usage & Prompting Guide](guide/model-usage/ming-3.0-tts-0.5b/ming-3-0-tts-0-5b.ipynb) |
| Ming-3.0-audio-tiny (9.3B) | Usage & Prompting Guide | Short/long audio understanding, thinking-mode QA, multi-audio comparison, spoken dialogue tags & Talker control | [Guide: Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide](guide/model-usage/ming-3.0-audio/ming-3-0-audio-tiny.ipynb) |
| Ming-3.0-asr-tiny (~8.6B–9B) | Usage & Prompting Guide | Context ASR hotwords & language hints, long-audio silence chunking, regional English accents & array sample rate | [Guide: Ming-3.0-asr-tiny (~8.6B–9B) Usage & Prompting Guide](guide/model-usage/ming-3.0-asr-tiny/ming-3-0-asr-tiny.ipynb) |

<a id="finetuning"></a>
### Post-Training & Fine-Tuning (`guide/finetuning/`)

Practical recipes for fine-tuning and evaluating Ling models on local or cloud hardware.

<p align="right">
  <b>English</b> | <a href="README-zh.md#finetuning">简体中文</a>
</p>

| Model | Device | Framework | Method | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Apple Silicon Mac (≥ 16GB) | AReno (MLX) | 4-bit QLoRA (SFT) | [Recipe: Split-Payment Decision Fine-Tuning with AReno](guide/finetuning/ling-3.0-tiny/mac-mlx-payment-lora.ipynb) |
| Ling-3.0-tiny | 8× NVIDIA H20 (96GB) | AReno | LoRA (SFT) | [Recipe: Full-Duplex Voice Dialogue (Turn-Taking)](guide/finetuning/ling-3.0-tiny/full-duplex-turn-taking-lora/full-duplex-turn-taking-lora.ipynb) |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Recipe: Agent Tool-Calling Safety (Cloud QLoRA Fine-Tuning)](guide/finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora.ipynb) |
| Ling-3.0-tiny | Single GPU (≥ 16GB) Training / Mac MLX Inference | AReno | LoRA (SFT + JEV Decision Head) | [Recipe: Agent Safety Gate (Allow / Ask / Deny Decision Model)](guide/finetuning/ling-3.0-tiny/agent-safety-gate/agent-safety-gate.ipynb) |
| Ling-3.0-tiny | Single NVIDIA A10 (24GB) | Transformers + PEFT | Native BF16 LoRA (SFT) | [Recipe: Open-Schema Tool Router (BFCL Official Eval)](guide/finetuning/ling-3.0-tiny/open-schema-tool-router/open-schema-tool-router.ipynb) |
| Ling-3.0-tiny | Single NVIDIA RTX 4090 (24GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Recipe: Traceable Dialogue Memory Update Engine](guide/finetuning/ling-3.0-tiny/traceable-dialogue-memory/traceable-dialogue-memory.ipynb) |
| Ling-3.0-tiny | Single NVIDIA A100 (40GB/80GB) or 2× RTX 5090 | Transformers + PEFT | Native BF16 LoRA (SFT + Recall-RLVR GRPO) | [Recipe: Lossless Block-Pointer Agent Context Compression](guide/finetuning/ling-3.0-tiny/agent-context-compressor/agent-context-compressor.ipynb) |
| Ling-3.0-tiny | Single NVIDIA RTX 4090 / A10 (24GB) | Transformers + PEFT | Native BF16 LoRA (SFT) | [Recipe: Scientific Claim Verification & Evidence Sentence Localization](guide/finetuning/ling-3.0-tiny/scientific-claim-verifier/scientific-claim-verifier.ipynb) |
| Ling-3.0-tiny | Free Kaggle / Colab T4 (16GB) Train / ≥ 8GB GPU Infer | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Recipe: Python Traceback Root-Cause Diagnosis & Single-Line Repair](guide/finetuning/ling-3.0-tiny/python-traceback-diagnosis/python-traceback-diagnosis.ipynb) |
| Ling-3.0-tiny | Free Kaggle 2× T4 / Single Colab T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Recipe: Long-Term Dialogue Memory Gain Critic (MemoryCritic)](guide/finetuning/ling-3.0-tiny/memorycritic/memorycritic.ipynb) |
| Ling-3.0-tiny | Single NVIDIA RTX 5070 Ti / T4 (16GB) | Transformers + PEFT + bitsandbytes | Last-Layer QLoRA (Single-Forward A/B Logit Decision) | [Recipe: High-Throughput Relation Decision Model (Materials Measurement Linking)](guide/finetuning/ling-3.0-tiny/mulms-measurement-linking/mulms-measurement-linking.ipynb) |

#### More Community Reference Recipes (`guide/finetuning/ling-3.0-tiny/more-recipes/`)

Additional community fine-tuning examples curated for hardware adaptation patterns, baseline evaluation diagnostics, and synthetic-vs-real dataset boundary analyses.

| Model | Device | Framework | Method | Info |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT | Native BF16 LoRA + 14-Day Date Lookup Table | [Reference: Chinese Notice-to-Calendar JSON Extraction](guide/finetuning/ling-3.0-tiny/more-recipes/notice-to-calendar-lora/notice-to-calendar-lora.ipynb) |
| Ling-3.0-tiny | Single RTX 4090 D (24GB) / Colab T4 | Transformers + PEFT + Packed NF4 Experts | Top-12-Layer QLoRA (vs. Deterministic Rule Baseline) | [Reference: Multi-Turn Optical Network Inspection Tool-Calling](guide/finetuning/ling-3.0-tiny/more-recipes/optical-inspection-tool-lora/optical-inspection-tool-lora.ipynb) |
| Ling-3.0-tiny | Free Kaggle / Colab T4 (16GB, SM75) | Transformers + PEFT + `torch_kda` | 4-bit QLoRA (Prompt Hygiene & Class-Imbalance Audit) | [Reference: Structured CVE Advisory Triage](guide/finetuning/ling-3.0-tiny/more-recipes/cve-triage-qlora/cve-triage-qlora.ipynb) |
| Ling-3.0-tiny | Free Kaggle / Colab T4 (16GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (In-Vocab vs. Unseen-Brand OOD Analysis) | [Reference: Chinese Product-Title Attribute Extraction](guide/finetuning/ling-3.0-tiny/more-recipes/product-title-attr-qlora/product-title-attr-qlora.ipynb) |
| Ling-3.0-tiny | Free Kaggle T4 (16GB) / Colab L4 | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (Query-Planner Heuristic & Dataset Critique) | [Reference: E-Commerce Multi-Turn RAG Query Planner](guide/finetuning/ling-3.0-tiny/more-recipes/webshop-query-planner/webshop-query-planner.ipynb) |

<a id="recommended-skills"></a>
### Agent Skills for Specialized Capabilities

Some of our models provide distinctive multimodal and agentic capabilities. To help users explore these features, we provide pre-built Agent Skills. You can download and use them locally, or clone the repository to let your agent inspect the skills, audit their safety, and assist you in experiencing the model capabilities.

These agent skills and their associated models include:

<p align="right">
  <b>English</b> | <a href="README-zh.md#recommended-skills">简体中文</a>
</p>

| Name | Demo Model | Description | Link |
| :--- | :--- | :--- | :--- |
| `image-to-editable-ppt` | Ming-Image-0.1-Design-Layer [Hugging Face](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.1-Design-Layer) | Reconstructs a slide image/screenshot into an editable native `.pptx` | [README](resources/recommended-skills/image-to-editable-ppt/README.md) |
| `ling-gui-agent-skill` | Ling-3.0-flash-VL [OpenRouter](https://openrouter.ai/models/inclusionai/ling-3.0-flash-vl) [Hugging Face](https://huggingface.co/inclusionAI/Ling-3.0-flash-VL) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-flash-VL) | Vision-grounded GUI automation across desktop (macOS/Win/Linux) and Android | [README](resources/recommended-skills/ling-gui-agent-skill/README.md) |
| `ling-ui-design` | Ming-Image-0.1-Design [Hugging Face](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.1-Design)<br>Ming-Image-0.1-Design-Layer [Hugging Face](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.1-Design-Layer) | Visual-first web UI generation, layer decomposition, asset extraction, and browser validation | [README](resources/recommended-skills/ling-ui-design/README.md) |

---

## Building Documentation

This project uses Jupytext to maintain all Jupyter Notebooks. All deployment guides and examples are authored in `src/` (MyST Markdown) and compiled to their delivery destinations via `scripts/compile_notebooks.py` (`*-zh.md` to `*-zh.ipynb`, `*.md` to `*.ipynb`).

After editing files under `src/`, run `python3 scripts/compile_notebooks.py` to compile the notebooks. Direct manual edits to `.ipynb` files are prohibited.

---

## Acknowledgements

- Special thanks to the NVIDIA team [@ly01325](https://github.com/ly01325) for optimizing and contributing the [SGLang Humming Deployment Guide](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-humming.ipynb), delivering Humming MoE operator acceleration, online FP8 LM Head, and MTP speculative decoding synergy on Grace Blackwell (GB10 / SM121) hardware.
- Thanks to [@sofan110](https://github.com/sofan110) for contributing the [Split-Payment Decision Fine-Tuning Guide on Mac with AReno](guide/finetuning/ling-3.0-tiny/mac-mlx-payment-lora.ipynb).
- Thanks to [@Dayuxiaoshui](https://github.com/Dayuxiaoshui) for contributing the [Full-Duplex Voice Dialogue Turn-Taking LoRA Fine-Tuning Guide](guide/finetuning/ling-3.0-tiny/full-duplex-turn-taking-lora/full-duplex-turn-taking-lora.ipynb).
- Thanks to [@lostlight530](https://github.com/lostlight530) for contributing the [Agent Tool-Calling Safety Cloud QLoRA Fine-Tuning Guide](guide/finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora.ipynb).
- Thanks to [@EricChan2028](https://github.com/EricChan2028) for contributing the [Agent Safety Gate AReno JEV Decision Model Fine-Tuning Guide](guide/finetuning/ling-3.0-tiny/agent-safety-gate/agent-safety-gate.ipynb).
- Thanks to [@loulanrevo](https://github.com/loulanrevo) for contributing the [Open-Schema Tool Router Single-GPU Native BF16 LoRA Fine-Tuning Guide](guide/finetuning/ling-3.0-tiny/open-schema-tool-router/open-schema-tool-router.ipynb).
- Thanks to [@QuantumHW](https://github.com/QuantumHW) for contributing the [Traceable Dialogue Memory Update Engine Single-GPU QLoRA Fine-Tuning Guide](guide/finetuning/ling-3.0-tiny/traceable-dialogue-memory/traceable-dialogue-memory.ipynb).
- Thanks to [@Asterldz](https://github.com/Asterldz) for contributing the [Lossless Block-Pointer Agent Context Compression Two-Stage BF16 LoRA + GRPO Guide](guide/finetuning/ling-3.0-tiny/agent-context-compressor/agent-context-compressor.ipynb).
- Thanks to [@yaodong-shen](https://github.com/yaodong-shen) for contributing the [Scientific Claim Verification and Evidence Sentence Localization BF16 LoRA Guide](guide/finetuning/ling-3.0-tiny/scientific-claim-verifier/scientific-claim-verifier.ipynb).
- Thanks to [@Zeyu66666](https://github.com/Zeyu66666) for contributing the [Python Traceback Root-Cause Diagnosis and Single-Line Repair 4-bit QLoRA Guide](guide/finetuning/ling-3.0-tiny/python-traceback-diagnosis/python-traceback-diagnosis.ipynb).
- Thanks to [@huoyiit](https://github.com/huoyiit) for contributing the [MemoryCritic Long-Term Dialogue Memory Gain Critic 4-bit QLoRA Guide](guide/finetuning/ling-3.0-tiny/memorycritic/memorycritic.ipynb).
- Thanks to [@0iostream](https://github.com/0iostream) for contributing the [High-Throughput Materials Measurement Relation Decision Model Last-Layer QLoRA Guide](guide/finetuning/ling-3.0-tiny/mulms-measurement-linking/mulms-measurement-linking.ipynb).
- Thanks to [@123456789532](https://github.com/123456789532) for contributing the [Chinese Notice-to-Calendar JSON Extraction Reference Tutorial](guide/finetuning/ling-3.0-tiny/more-recipes/notice-to-calendar-lora/notice-to-calendar-lora.ipynb).
- Thanks to [@ljh136123](https://github.com/ljh136123) for contributing the [Multi-Turn Optical Network Inspection Tool-Calling Reference Tutorial](guide/finetuning/ling-3.0-tiny/more-recipes/optical-inspection-tool-lora/optical-inspection-tool-lora.ipynb).
- Thanks to [@DdaiIsyy](https://github.com/DdaiIsyy) for contributing the [Structured CVE Advisory Triage Free-T4 QLoRA Reference Tutorial](guide/finetuning/ling-3.0-tiny/more-recipes/cve-triage-qlora/cve-triage-qlora.ipynb).
- Thanks to [@startover666](https://github.com/startover666) for contributing the [Chinese Product-Title Attribute Extraction QLoRA Reference Tutorial](guide/finetuning/ling-3.0-tiny/more-recipes/product-title-attr-qlora/product-title-attr-qlora.ipynb).
- Thanks to [@AaronYue77](https://github.com/AaronYue77) for contributing the [E-Commerce Multi-Turn RAG Query Planner QLoRA Reference Tutorial](guide/finetuning/ling-3.0-tiny/more-recipes/webshop-query-planner/webshop-query-planner.ipynb).
