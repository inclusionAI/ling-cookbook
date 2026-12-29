<p align="right">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

# Ling Cookbook

> `inclusionAI/ling-cookbook` 是 Ling 系列大语言模型的部署与开发指南仓库，提供已验证的硬件部署方案和模型的工程特性与使用技巧。当前正在开发中。

---

## 相关资源与社群

- **官方网站**：[ant-ling.com](https://www.ant-ling.com/)
- **Hugging Face**：[inclusionAI](https://huggingface.co/inclusionAI)
- **ModelScope**：[inclusionAI](https://www.modelscope.cn/organization/inclusionAI)
- **GitHub**：[inclusionAI/ling-cookbook](https://github.com/inclusionAI/ling-cookbook)
- **Discord**：[Ling Community](https://discord.com/invite/GNaQc8WC5T)
- **X (Twitter)**：[@AntLingAGI](https://x.com/AntLingAGI)

---

## 内容目录

### 本地部署 (`guide/local-deploy/`)

包含在消费级硬件和设备上部署 Ling 系列模型提供推理服务的示例。

#### Ling-3.0-flash

<p align="right">
  <a href="README.md#ling-30-flash">English</a> | <b>简体中文</b>
</p>

| 模型 | 设备 | 框架 | 量化 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-flash | 单台 NVIDIA DGX Spark | SGLang | MXFP4 (速度优化) | [文档: SGLang MXFP4 Humming 优化部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-humming-zh.ipynb) |
| Ling-3.0-flash | 单台 NVIDIA DGX Spark | SGLang | MXFP4 | [文档: SGLang MXFP4 部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-zh.ipynb) |
| Ling-3.0-flash | 单台 NVIDIA DGX Spark | SGLang | INT4 | [文档: SGLang INT4 部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-int4-zh.ipynb) |
| Ling-3.0-flash | 单台 NVIDIA DGX Spark | vLLM | FP4 | [文档: vLLM FP4 部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-vllm-ling-3-flash-fp4-zh.ipynb) |
| Ling-3.0-flash | 单台 NVIDIA DGX Spark | vLLM | INT4 | [文档: vLLM INT4 部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-vllm-ling-3-flash-int4-zh.ipynb) |
| Ling-3.0-flash | 单台 NVIDIA DGX Spark | llama.cpp | GGUF (Q6_K / Q4_K) | [文档: llama.cpp GGUF 部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-llamacpp-ling-3-flash-q4-gguf-zh.ipynb) |

#### Ling-3.0-flash-VL

<p align="right">
  <a href="README.md#ling-30-flash-vl">English</a> | <b>简体中文</b>
</p>

| 模型 | 设备 | 框架 | 量化 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-flash-VL | 单台 NVIDIA DGX Spark | SGLang | INT4 | [文档: SGLang INT4 部署指南](guide/local-deploy/ling-3.0-flash-vl/dgx-spark-sglang-ling-3-flash-vl-int4-zh.ipynb) |
| Ling-3.0-flash-VL | 单台 NVIDIA DGX Spark | vLLM | INT4 | [文档: vLLM INT4 部署指南](guide/local-deploy/ling-3.0-flash-vl/dgx-spark-vllm-ling-3-flash-vl-int4-zh.ipynb) |
| Ling-3.0-flash-VL | 单台 NVIDIA DGX Spark | llama.cpp | GGUF (Q4_K_M) | [文档: llama.cpp GGUF 部署指南](guide/local-deploy/ling-3.0-flash-vl/dgx-spark-llamacpp-ling-3-flash-vl-q4-gguf-zh.ipynb) |

#### Ling-3.0-flash-Fin

<p align="right">
  <a href="README.md#ling-30-flash-fin">English</a> | <b>简体中文</b>
</p>

| 模型 | 设备 | 框架 | 量化 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-flash-Fin | 单台 NVIDIA DGX Spark | SGLang | MXFP4 (速度优化) | [文档: SGLang MXFP4 Humming 优化部署指南](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-sglang-ling-3-flash-fin-mxfp4-humming-zh.ipynb) |
| Ling-3.0-flash-Fin | 单台 NVIDIA DGX Spark | SGLang | MXFP4 | [文档: SGLang MXFP4 部署指南](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-sglang-ling-3-flash-fin-mxfp4-zh.ipynb) |
| Ling-3.0-flash-Fin | 单台 NVIDIA DGX Spark | vLLM | FP4 | [文档: vLLM FP4 部署指南](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-vllm-ling-3-flash-fin-fp4-zh.ipynb) |
| Ling-3.0-flash-Fin | 单台 NVIDIA DGX Spark | llama.cpp | GGUF (Q4_K_M) | [文档: llama.cpp GGUF 部署指南](guide/local-deploy/ling-3.0-flash-fin/dgx-spark-llamacpp-ling-3-flash-fin-q4-gguf-zh.ipynb) |

#### Ling-3.0-tiny

<p align="right">
  <a href="README.md#ling-30-tiny">English</a> | <b>简体中文</b>
</p>

| 模型 | 设备 | 框架 | 量化 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | 单台 NVIDIA DGX Spark | llama.cpp | BF16 (GGUF) | [文档: llama.cpp BF16 部署指南](guide/local-deploy/ling-3.0-tiny/dgx-spark-llamacpp-ling-3-tiny-bf16-gguf-zh.ipynb) |
| Ling-3.0-tiny | 单台 NVIDIA DGX Spark | SGLang | BF16 | [文档: SGLang BF16 部署指南](guide/local-deploy/ling-3.0-tiny/dgx-spark-sglang-ling-3-tiny-bf16-zh.ipynb) |
| Ling-3.0-tiny | 单台 NVIDIA DGX Spark | vLLM | BF16 | [文档: vLLM BF16 部署指南](guide/local-deploy/ling-3.0-tiny/dgx-spark-vllm-ling-3-tiny-bf16-zh.ipynb) |
| Ling-3.0-tiny | Apple Silicon Mac | Ollama | INT4 / FP8 / BF16 | [文档: Ollama 端侧部署指南](guide/local-deploy/ling-3.0-tiny/mac-ollama-ling-3-tiny-zh.ipynb) |
| Ling-3.0-tiny | Apple Silicon Mac | llama.cpp | BF16 / Q8_0 / Q4_K_M (GGUF) | [文档: llama.cpp Metal 端侧部署指南](guide/local-deploy/ling-3.0-tiny/mac-llamacpp-ling-3-tiny-zh.ipynb) |
| Ling-3.0-tiny | Apple Silicon Mac | MLX | BF16 / MXFP8 / 4-bit | [文档: MLX-LM 原生端侧部署指南](guide/local-deploy/ling-3.0-tiny/mac-mlx-ling-3-tiny-zh.ipynb) |

<a id="ming-30-speech"></a>
#### Ming-3.0 语音系列

<p align="right">
  <a href="README.md#ming-30-speech">English</a> | <b>简体中文</b>
</p>

| 模型 | 设备 | 框架 | 量化 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ming-3.0-tts (tiny / 0.5B) | Apple Silicon Mac | MLX-Audio | BF16 / 8-bit / 4-bit | [文档: MLX-Audio 端侧部署指南](guide/local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb) |
| Ming-3.0-audio-tiny | Apple Silicon Mac | MLX-Audio | BF16 / 8-bit / 4-bit | [文档: MLX-Audio 端侧部署指南](guide/local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny-zh.ipynb) |
| Ming-3.0-asr-tiny | Apple Silicon Mac | MLX-Audio | BF16 / 8-bit / 4-bit | [文档: MLX-Audio 端侧部署指南](guide/local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny-zh.ipynb) |

<a id="ming-image-02"></a>
#### Ming-Image-0.2 视觉设计系列

| 模型 | 设备 | 框架 | 量化 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ming-Image-0.2-Design | Apple Silicon Mac (≥ 16GB) | MLX (纯 Python) | Q8 MLLM + BF16 DiT | [文档: MLX 端侧部署指南](guide/local-deploy/ming-image-0.2-design/mac-mlx-ming-image-0-2-design-zh.ipynb) |
| Ming-Image-0.2-Design-Layer | Apple Silicon Mac (≥ 16GB) | MLX (纯 Python) | Q8 MLLM + BF16 DiT | [文档: MLX 端侧部署指南](guide/local-deploy/ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer-zh.ipynb) |

<a id="model-usage"></a>
### 模型使用与提示词指南 (`guide/model-usage/`)

基于实际测试与人工复核整理的跨硬件提示词写法、参数与通道选型、长文本合成实践以及 Do's / Don'ts。

<p align="right">
  <a href="README.md#model-usage">English</a> | <b>简体中文</b>
</p>

| 模型 / 系列 | 主题 | 适用任务 | 说明 |
| :--- | :--- | :--- | :--- |
| Ming-3.0-tts-tiny (7.9B) | 使用与提示词指南 | 音色与语气控制、参考音频规范、批量捏音、副语言标签、跨语种克隆、长文本合成 | [文档: Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](guide/model-usage/ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb) |
| Ming-3.0-tts-0.5B | 使用与提示词指南 | 情绪控制、参考音频与跨模型捏音边界、副语言标签、自动切分长文本克隆 | [文档: Ming-3.0-tts-0.5B 使用与提示词指南](guide/model-usage/ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb) |
| Ming-3.0-audio-tiny (9.3B) | 使用与提示词指南 | 短录音与外语长录音理解、思考模式语音问答、多音频对比、语音对话与内置合成控制 | [文档: Ming-3.0-audio-tiny (9.3B) 使用与提示词指南](guide/model-usage/ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb) |
| Ming-3.0-asr-tiny (~8.6B–9B) | 使用与提示词指南 | 词汇表纠正专有名词、长录音切段转写、方言自动识别、内存音频数组与预处理 | [文档: Ming-3.0-asr-tiny (~8.6B–9B) 使用与提示词指南](guide/model-usage/ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb) |
| Ming-Image-0.2-Design | 使用与提示词调优指南 | Figma 结构化 JSON 排版、原生透明底生成与编辑门控、素瓶贴标、纯视觉画风参考、小配饰正向锚定与 2048 小字 | [文档: Ming-Image-0.2-Design 使用与提示词调优指南](guide/model-usage/ming-image-0.2-design/ming-image-0-2-design-zh.ipynb) |
| Ming-Image-0.2-Design-Layer | 使用与拆层调优指南 | 物理前后顺序、0–999 边界框与独立阴影分离、2D 角色绑定拆件、无痕物体与气泡消除、密集卡片合框、单层局部精修与 `.ora` 导出 | [文档: Ming-Image-0.2-Design-Layer 使用与拆层调优指南](guide/model-usage/ming-image-0.2-design-layer/ming-image-0-2-design-layer-zh.ipynb) |

<a id="finetuning"></a>
### 后训练与微调 (`guide/finetuning/`)

包含基于 Ling 系列模型进行端侧或云端微调与评测的实践示例。

<p align="right">
  <a href="README.md#finetuning">English</a> | <b>简体中文</b>
</p>

| 模型 | 设备 | 框架 | 方法 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Apple Silicon Mac (≥ 16GB) | AReno (MLX) | 4-bit QLoRA (SFT) | [文档: 基于 AReno 微调模拟组合支付决策](guide/finetuning/ling-3.0-tiny/mac-mlx-payment-lora-zh.ipynb) |
| Ling-3.0-tiny | 8× NVIDIA H20 (96GB) | AReno | LoRA (SFT) | [文档: 全双工语音对话（话轮管理）](guide/finetuning/ling-3.0-tiny/full-duplex-turn-taking-lora/full-duplex-turn-taking-lora-zh.ipynb) |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [文档: Agent 工具调用安全（用云端平台微调）](guide/finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora-zh.ipynb) |
| Ling-3.0-tiny | 单卡 GPU (≥ 16GB) 训练 / Mac MLX 推理 | AReno | LoRA（SFT + JEV 决策头） | [文档: Agent 安全闸门（放行 / 询问 / 拦截决策模型）](guide/finetuning/ling-3.0-tiny/agent-safety-gate/agent-safety-gate-zh.ipynb) |
| Ling-3.0-tiny | 单卡 NVIDIA A10 (24GB) | Transformers + PEFT | 原生 BF16 LoRA (SFT) | [文档: 通用工具调用路由（Open-Schema Tool Router + BFCL 评测）](guide/finetuning/ling-3.0-tiny/open-schema-tool-router/open-schema-tool-router-zh.ipynb) |
| Ling-3.0-tiny | 单卡 NVIDIA RTX 4090 (24GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [文档: 可追溯的对话记忆更新引擎](guide/finetuning/ling-3.0-tiny/traceable-dialogue-memory/traceable-dialogue-memory-zh.ipynb) |
| Ling-3.0-tiny | 单卡 NVIDIA A100 (40GB/80GB) 或双卡 RTX 5090 | Transformers + PEFT | 原生 BF16 LoRA（SFT + Recall-RLVR GRPO） | [文档: Agent 长上下文无损块抽取压缩](guide/finetuning/ling-3.0-tiny/agent-context-compressor/agent-context-compressor-zh.ipynb) |
| Ling-3.0-tiny | 单卡 NVIDIA RTX 4090 / A10 (24GB) | Transformers + PEFT | 原生 BF16 LoRA (SFT) | [文档: 科学声明核查与论文证据句定位](guide/finetuning/ling-3.0-tiny/scientific-claim-verifier/scientific-claim-verifier-zh.ipynb) |
| Ling-3.0-tiny | 免费 Kaggle / Colab T4 (16GB) 训练 / ≥ 8GB GPU 推理 | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [文档: Python 运行报错根因诊断与单行修复](guide/finetuning/ling-3.0-tiny/python-traceback-diagnosis/python-traceback-diagnosis-zh.ipynb) |
| Ling-3.0-tiny | 免费 Kaggle 双 T4 / Colab T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [文档: 对话长期记忆增益判别器（MemoryCritic）](guide/finetuning/ling-3.0-tiny/memorycritic/memorycritic-zh.ipynb) |
| Ling-3.0-tiny | 单卡 NVIDIA RTX 5070 Ti / T4 (16GB) | Transformers + PEFT + bitsandbytes | 末层轻量 QLoRA（单前向 A/B Logit 判别） | [文档: 高速关系判别模型（材料科学测量链接）](guide/finetuning/ling-3.0-tiny/mulms-measurement-linking/mulms-measurement-linking-zh.ipynb) |

#### 更多社区微调参考 (`guide/finetuning/ling-3.0-tiny/more-recipes/`)

收录具有特定硬件算子适配、基线诊断或合成数据边界复盘参考价值的社区微调示例。

| 模型 | 设备 | 框架 | 方法 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT | 原生 BF16 LoRA + 14 天日期速查表 | [参考: 中文群通知转日程 JSON 抽取](guide/finetuning/ling-3.0-tiny/more-recipes/notice-to-calendar-lora/notice-to-calendar-lora-zh.ipynb) |
| Ling-3.0-tiny | 单卡 RTX 4090 D (24GB) / Colab T4 | Transformers + PEFT + NF4 专家打包 | 顶部 12 层 QLoRA（附确定性代码基线对照） | [参考: 光传输网多轮受控工具巡检](guide/finetuning/ling-3.0-tiny/more-recipes/optical-inspection-tool-lora/optical-inspection-tool-lora-zh.ipynb) |
| Ling-3.0-tiny | 免费 Kaggle / Colab T4 (16GB, SM75) | Transformers + PEFT + `torch_kda` | 4-bit QLoRA（含提示词基线与类别偏置复盘） | [参考: 安全漏洞公告结构化分诊](guide/finetuning/ling-3.0-tiny/more-recipes/cve-triage-qlora/cve-triage-qlora-zh.ipynb) |
| Ling-3.0-tiny | 免费 Kaggle / Colab T4 (16GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA（含开放陌生品牌泛化对照） | [参考: 中文商品标题属性抽取](guide/finetuning/ling-3.0-tiny/more-recipes/product-title-attr-qlora/product-title-attr-qlora-zh.ipynb) |
| Ling-3.0-tiny | 免费 Kaggle T4 (16GB) / Colab L4 | Transformers + PEFT + bitsandbytes | 4-bit QLoRA（前置规划架构与数据分布复盘） | [参考: 电商多轮问答结构化查询规划器](guide/finetuning/ling-3.0-tiny/more-recipes/webshop-query-planner/webshop-query-planner-zh.ipynb) |

<a id="recommended-skills"></a>
### 部分能力 Agent Skill

我们的部分模型提供了相对独特的多模态 / Agentic 能力。为了方便大家体验这些能力，我们提供了一些预制 Agent Skill 。你可以下载到本地使用，也可以 clone 仓库，让你的 agent 阅读这些 skill，审计其安全性，并协助你体验模型能力。

这些 agent skill 和对应的模型包括：

<p align="right">
  <a href="README.md#recommended-skills">English</a> | <b>简体中文</b>
</p>

| 名字 | 演示模型 | 简单介绍 | 链接 |
| :--- | :--- | :--- | :--- |
| `image-to-editable-ppt` | Ming-Image-0.1-Design-Layer [Hugging Face](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.1-Design-Layer) | 将单张幻灯片图片/截图逆向重建为原生可编辑 `.pptx` | [README](resources/recommended-skills/image-to-editable-ppt/README-zh.md) |
| `ling-gui-agent-skill` | Ling-3.0-flash-VL [OpenRouter](https://openrouter.ai/models/inclusionai/ling-3.0-flash-vl) [Hugging Face](https://huggingface.co/inclusionAI/Ling-3.0-flash-VL) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-flash-VL) | 基于视觉定位与键鼠/触控操作的跨平台桌面与 Android GUI 自动化 | [README](resources/recommended-skills/ling-gui-agent-skill/README-zh.md) |
| `ling-ui-design` | Ming-Image-0.1-Design [Hugging Face](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.1-Design)<br>Ming-Image-0.1-Design-Layer [Hugging Face](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer) [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.1-Design-Layer) | 视觉优先的前端界面生成、图层解耦、切图提取与浏览器端自动化校验 | [README](resources/recommended-skills/ling-ui-design/README.md) |

---

## 构建文档

本项目用 Jupytext 维护所有 Jupyter Notebook。所有部署指南及用例源码维护在 `src/` 中；由 `scripts/compile_notebooks.py` 构建到根目录下的各交付目录（`*-zh.md` 对应构建至 `*-zh.ipynb`，`*.md` 对应构建至 `*.ipynb`）。 

修改 `src/` 下的内容后，运行 `python3 scripts/compile_notebooks.py` 即可完成文档构建。严禁直接编辑 Jupyter Notebook 文件。

---

## 致谢

- 感谢 Nvidia 团队 [@ly01325](https://github.com/ly01325) 优化和提供 [SGLang Humming 优化部署指南](guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-humming-zh.ipynb)，针对 Grace Blackwell (GB10 / SM121) 硬件实现了 Humming MoE 算子加速、在线 FP8 LM Head 与 MTP 投机解码协同优化。
- 感谢 [@sofan110](https://github.com/sofan110) 提供 [基于 AReno 在 Mac 上微调 Ling-3.0-tiny 模拟组合支付决策指南](guide/finetuning/ling-3.0-tiny/mac-mlx-payment-lora-zh.ipynb)。
- 感谢 [@Dayuxiaoshui](https://github.com/Dayuxiaoshui) 提供 [基于 AReno LoRA 微调 Ling-3.0-tiny 全双工语音对话话轮管理指南](guide/finetuning/ling-3.0-tiny/full-duplex-turn-taking-lora/full-duplex-turn-taking-lora-zh.ipynb)。
- 感谢 [@lostlight530](https://github.com/lostlight530) 提供 [基于 Google Colab QLoRA 微调 Ling-3.0-tiny Agent 工具调用安全指南](guide/finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora-zh.ipynb)。
- 感谢 [@EricChan2028](https://github.com/EricChan2028) 提供 [基于 AReno JEV 微调 Ling-3.0-tiny Agent 安全闸门决策模型指南](guide/finetuning/ling-3.0-tiny/agent-safety-gate/agent-safety-gate-zh.ipynb)。
- 感谢 [@loulanrevo](https://github.com/loulanrevo) 提供 [单卡原生 BF16 LoRA 微调 Ling-3.0-tiny 通用工具调用路由指南](guide/finetuning/ling-3.0-tiny/open-schema-tool-router/open-schema-tool-router-zh.ipynb)。
- 感谢 [@QuantumHW](https://github.com/QuantumHW) 提供 [单卡 QLoRA 微调 Ling-3.0-tiny 可追溯对话记忆更新引擎指南](guide/finetuning/ling-3.0-tiny/traceable-dialogue-memory/traceable-dialogue-memory-zh.ipynb)。
- 感谢 [@Asterldz](https://github.com/Asterldz) 提供 [两阶段 BF16 LoRA + GRPO 微调 Ling-3.0-tiny Agent 长上下文无损块抽取压缩指南](guide/finetuning/ling-3.0-tiny/agent-context-compressor/agent-context-compressor-zh.ipynb)。
- 感谢 [@yaodong-shen](https://github.com/yaodong-shen) 提供 [单卡原生 BF16 LoRA 微调 Ling-3.0-tiny 科学声明核查与论文证据句定位指南](guide/finetuning/ling-3.0-tiny/scientific-claim-verifier/scientific-claim-verifier-zh.ipynb)。
- 感谢 [@Zeyu66666](https://github.com/Zeyu66666) 提供 [云端 T4 4-bit QLoRA 微调 Ling-3.0-tiny Python 运行报错根因诊断与单行修复指南](guide/finetuning/ling-3.0-tiny/python-traceback-diagnosis/python-traceback-diagnosis-zh.ipynb)。
- 感谢 [@huoyiit](https://github.com/huoyiit) 提供 [4-bit QLoRA 微调 Ling-3.0-tiny 对话长期记忆增益判别器（MemoryCritic）指南](guide/finetuning/ling-3.0-tiny/memorycritic/memorycritic-zh.ipynb)。
- 感谢 [@0iostream](https://github.com/0iostream) 提供 [末层轻量 QLoRA 单前向微调 Ling-3.0-tiny 材料科学测量关系判别模型指南](guide/finetuning/ling-3.0-tiny/mulms-measurement-linking/mulms-measurement-linking-zh.ipynb)。
- 感谢 [@123456789532](https://github.com/123456789532) 提供 [结合确定性日历表微调 Ling-3.0-tiny 中文群通知转日程 JSON 抽取参考教程](guide/finetuning/ling-3.0-tiny/more-recipes/notice-to-calendar-lora/notice-to-calendar-lora-zh.ipynb)。
- 感谢 [@ljh136123](https://github.com/ljh136123) 提供 [顶部注意力层 QLoRA 微调 Ling-3.0-tiny 光传输网多轮受控工具巡检参考教程](guide/finetuning/ling-3.0-tiny/more-recipes/optical-inspection-tool-lora/optical-inspection-tool-lora-zh.ipynb)。
- 感谢 [@DdaiIsyy](https://github.com/DdaiIsyy) 提供 [免费 T4 4-bit QLoRA 微调 Ling-3.0-tiny 安全漏洞公告结构化分诊参考教程](guide/finetuning/ling-3.0-tiny/more-recipes/cve-triage-qlora/cve-triage-qlora-zh.ipynb)。
- 感谢 [@startover666](https://github.com/startover666) 提供 [单卡 T4 QLoRA 微调 Ling-3.0-tiny 中文商品标题属性抽取参考教程](guide/finetuning/ling-3.0-tiny/more-recipes/product-title-attr-qlora/product-title-attr-qlora-zh.ipynb)。
- 感谢 [@AaronYue77](https://github.com/AaronYue77) 提供 [4-bit QLoRA 微调 Ling-3.0-tiny 电商多轮问答结构化查询规划器参考教程](guide/finetuning/ling-3.0-tiny/more-recipes/webshop-query-planner/webshop-query-planner-zh.ipynb)。

