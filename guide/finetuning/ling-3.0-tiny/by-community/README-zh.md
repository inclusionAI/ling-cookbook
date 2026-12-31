<p align="right">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

# 社区贡献微调教程 (`by-community`)

[返回仓库主目录](../../../../README-zh.md#finetuning)

## 使用前安全提示

> [!IMPORTANT]
> 本目录（含 `more-recipes/` 子目录）收录的微调教程、配套脚本以及教程中引用的外部模型权重（LoRA Adapter）与数据集均由社区开发者提供。
>
> 在使用之前请注意内容安全与运行环境安全：
> - 下载外部托管的权重包、数据集或执行任何脚本前，请自行审查代码逻辑、依赖包版本、数据内容安全与上游数据许可证条款。
> - 建议始终在无敏感凭证的隔离容器、云端临时实例或受限沙箱环境中运行第三方训练与评测代码，不要在生产机器或存有敏感数据的宿主环境中直接执行未经审计的脚本。

---

## 社区微调教程目录（`Ling-3.0-tiny`）

| 模型 | 设备 | 框架 | 方法 | 说明 | 贡献者 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | 8× NVIDIA H20 (96GB) | AReno | LoRA (SFT) | [全双工语音对话（话轮管理）](full-duplex-turn-taking-lora/full-duplex-turn-taking-lora-zh.ipynb) | [@Dayuxiaoshui](https://github.com/Dayuxiaoshui) |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Agent 工具调用安全（用云端平台微调）](agent-tool-safety-qlora/agent-tool-safety-qlora-zh.ipynb) | [@lostlight530](https://github.com/lostlight530) |
| Ling-3.0-tiny | 单卡 GPU (≥ 16GB) 训练 / Mac MLX 推理 | AReno | LoRA（SFT + JEV 决策头） | [Agent 安全闸门（放行 / 询问 / 拦截决策模型）](agent-safety-gate/agent-safety-gate-zh.ipynb) | [@EricChan2028](https://github.com/EricChan2028) |
| Ling-3.0-tiny | 单卡 NVIDIA A10 (24GB) | Transformers + PEFT | 原生 BF16 LoRA (SFT) | [通用工具调用路由（Open-Schema Tool Router + BFCL 评测）](open-schema-tool-router/open-schema-tool-router-zh.ipynb) | [@loulanrevo](https://github.com/loulanrevo) |
| Ling-3.0-tiny | 单卡 NVIDIA RTX 4090 (24GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [可追溯的对话记忆更新引擎](traceable-dialogue-memory/traceable-dialogue-memory-zh.ipynb) | [@QuantumHW](https://github.com/QuantumHW) |
| Ling-3.0-tiny | 单卡 NVIDIA A100 (40GB/80GB) 或双卡 RTX 5090 | Transformers + PEFT | 原生 BF16 LoRA（SFT + Recall-RLVR GRPO） | [Agent 长上下文无损块抽取压缩](agent-context-compressor/agent-context-compressor-zh.ipynb) | [@Asterldz](https://github.com/Asterldz) |
| Ling-3.0-tiny | 单卡 NVIDIA RTX 4090 / A10 (24GB) | Transformers + PEFT | 原生 BF16 LoRA (SFT) | [科学声明核查与论文证据句定位](scientific-claim-verifier/scientific-claim-verifier-zh.ipynb) | [@yaodong-shen](https://github.com/yaodong-shen) |
| Ling-3.0-tiny | 免费 Kaggle / Colab T4 (16GB) 训练 / ≥ 8GB GPU 推理 | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [Python 运行报错根因诊断与单行修复](python-traceback-diagnosis/python-traceback-diagnosis-zh.ipynb) | [@Zeyu66666](https://github.com/Zeyu66666) |
| Ling-3.0-tiny | 免费 Kaggle 双 T4 / Colab T4 (15GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA (SFT) | [对话长期记忆增益判别器（MemoryCritic）](memorycritic/memorycritic-zh.ipynb) | [@huoyiit](https://github.com/huoyiit) |
| Ling-3.0-tiny | 单卡 NVIDIA RTX 5070 Ti / T4 (16GB) | Transformers + PEFT + bitsandbytes | 末层轻量 QLoRA（单前向 A/B Logit 判别） | [高速关系判别模型（材料科学测量链接）](mulms-measurement-linking/mulms-measurement-linking-zh.ipynb) | [@0iostream](https://github.com/0iostream) |
| Ling-3.0-tiny | 单卡 / 双卡 NVIDIA A100 (40GB) 或 ≥ 24GB 显卡 | Transformers + PEFT | 原生 BF16 Surgical MoE LoRA + 沙盒反馈闭环 | [上下文感知 Excel 公式自动修复（显式报错 + 静默多测）](excel-formula-repair-lora/excel-formula-repair-lora-zh.ipynb) | [@zhiguang127](https://github.com/zhiguang127) |

---

## 更多社区微调参考（`more-recipes/`）

以下示例保留了特定硬件算子适配、确定性规则基线对照、提示词公平性诊断或合成数据泛化边界复盘等工程讨论，供拓展参考：

| 模型 | 设备 | 框架 | 方法 | 说明 | 贡献者 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ling-3.0-tiny | Google Colab L4 (22GB) / T4 (15GB) | Transformers + PEFT | 原生 BF16 LoRA + 14 天日期速查表 | [中文群通知转日程 JSON 抽取](more-recipes/notice-to-calendar-lora/notice-to-calendar-lora-zh.ipynb) | [@123456789532](https://github.com/123456789532) |
| Ling-3.0-tiny | 单卡 RTX 4090 D (24GB) / Colab T4 | Transformers + PEFT + NF4 专家打包 | 顶部 12 层 QLoRA（附确定性代码基线对照） | [光传输网多轮受控工具巡检](more-recipes/optical-inspection-tool-lora/optical-inspection-tool-lora-zh.ipynb) | [@ljh136123](https://github.com/ljh136123) |
| Ling-3.0-tiny | 免费 Kaggle / Colab T4 (16GB, SM75) | Transformers + PEFT + `torch_kda` | 4-bit QLoRA（含提示词基线与类别偏置复盘） | [安全漏洞公告结构化分诊](more-recipes/cve-triage-qlora/cve-triage-qlora-zh.ipynb) | [@DdaiIsyy](https://github.com/DdaiIsyy) |
| Ling-3.0-tiny | 免费 Kaggle / Colab T4 (16GB) | Transformers + PEFT + bitsandbytes | 4-bit QLoRA（含开放陌生品牌泛化对照） | [中文商品标题属性抽取](more-recipes/product-title-attr-qlora/product-title-attr-qlora-zh.ipynb) | [@startover666](https://github.com/startover666) |
| Ling-3.0-tiny | 免费 Kaggle T4 (16GB) / Colab L4 | Transformers + PEFT + bitsandbytes | 4-bit QLoRA（前置规划架构与数据分布复盘） | [电商多轮问答结构化查询规划器](more-recipes/webshop-query-planner/webshop-query-planner-zh.ipynb) | [@AaronYue77](https://github.com/AaronYue77) |

---

## 致谢

感谢 [@Dayuxiaoshui](https://github.com/Dayuxiaoshui)、[@lostlight530](https://github.com/lostlight530)、[@EricChan2028](https://github.com/EricChan2028)、[@loulanrevo](https://github.com/loulanrevo)、[@QuantumHW](https://github.com/QuantumHW)、[@Asterldz](https://github.com/Asterldz)、[@yaodong-shen](https://github.com/yaodong-shen)、[@Zeyu66666](https://github.com/Zeyu66666)、[@huoyiit](https://github.com/huoyiit)、[@0iostream](https://github.com/0iostream)、[@zhiguang127](https://github.com/zhiguang127)、[@123456789532](https://github.com/123456789532)、[@ljh136123](https://github.com/ljh136123)、[@DdaiIsyy](https://github.com/DdaiIsyy)、[@startover666](https://github.com/startover666) 与 [@AaronYue77](https://github.com/AaronYue77) 为 Ling 社区贡献以上微调实践用例。
