# Ling-3.0-tiny CUDA/Triton 训练日志分类与证据定位

这份 Recipe 将一段训练失败日志转成结构化 JSON，输出故障类别和支持该判断的日志行号。它覆盖 CUDA 显存不足、CUDA 初始化错误、dtype 不匹配、Triton 编译失败、分布式超时和证据不足六类。对应轻训营 [Ling Cookbook #11](https://github.com/inclusionAI/ling-cookbook/issues/11)。

例如，输入 [example.txt](example.txt) 的预期结果为

```json
{"category":"dtype_mismatch","evidence_lines":[3]}
```

行号从 1 开始。已知类别应给出一到两条直接证据。证据不足时输出 `{"category":"unknown","evidence_lines":[]}`。

## 数据与指标

`data.py` 使用固定种子生成 648 段合成日志，按诊断模板划分为 480 条训练、72 条验证和 96 条测试。各类别在每个划分内均衡，测试中的错误文本模板与训练模板分离。前后文包含 BF16、历史 OOM、Triton 和分布式初始化等干扰项。生成器记录样本数、模板 ID 和文件 SHA-256。

评测在相同测试集、量化底座、提示和解码参数上分别运行基座和微调版本。指标包括合法 JSON 结构率、类别准确率、类别 Macro-F1、证据行 F1、证据行完全匹配率和类别与证据联合完全匹配率。公开结果的结论范围为合成日志。

## 复现

在 Linux 上安装支持目标 GPU 的 CUDA 版 PyTorch。这份配置以单张支持原生 BF16 的 NVIDIA GPU、4-bit NF4 和 rank 8 LoRA 为目标。底座是 [官方 Ling-3.0-tiny](https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny)，ModelScope revision 为 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`。使用固定的官方快照，因为模型加载会执行该快照的模型代码。

```bash
python -m pip install -r requirements.txt
python -m pip install modelscope
modelscope download --model inclusionAI/Ling-3.0-tiny \
  --revision 0a9ee734a409577fa0cff0ff48b48df008e7d8d4 \
  --local_dir models/Ling-3.0-tiny
python -m unittest -v
python data.py --out-dir runs/data
```

先跑两步验证加载、反向传播和 adapter 导出，然后在独立目录进行完整训练。参数见 [config.json](config.json)。训练时只对答案 JSON 和结束标记计损失。超长样本会报错，便于保留原始行号和完整监督信号。

```bash
export CUDA_VISIBLE_DEVICES=0
python recipe.py train --model models/Ling-3.0-tiny --train-file runs/data/train.jsonl \
  --output-dir runs/smoke --max-steps 2
python recipe.py train --model models/Ling-3.0-tiny --train-file runs/data/train.jsonl \
  --output-dir runs/adapter --save-steps 20
python recipe.py eval --model models/Ling-3.0-tiny --adapter runs/adapter \
  --test-file runs/data/test.jsonl --output-dir runs/eval
python recipe.py infer --model models/Ling-3.0-tiny --adapter runs/adapter --log example.txt
```

训练目录包含 adapter 和 `train_metrics.json`，后者记录实测峰值显存、训练步和依赖版本。中断后可保持训练配置、数据及输出目录一致，给同一条训练命令加上 `--resume-from-checkpoint runs/adapter/checkpoint-20`，路径换成最近完成的 checkpoint。评测目录保存逐条生成结果和 `scores.json`。对未见故障或过短日志，应结合原始日志核查模型输出和证据行。

发布包包含 LoRA adapter、648 条合成日志、训练配置、逐条预测和评测指标。下载后在本目录解压并校验。最后两条命令用包里的测试集和逐条输出复算指标，可在 CPU 上运行。[下载权重、数据与评测包](https://github.com/diplomatK/ling-cookbook/releases/download/cuda-log-triage-v1/ling-cuda-log-triage-v1.zip)

```bash
unzip ling-cuda-log-triage-v1.zip -d release
(cd release && sha256sum -c SHA256SUMS)
python recipe.py infer --model models/Ling-3.0-tiny --adapter release/adapter --log example.txt
python recipe.py score --test-file release/data/test.jsonl --predictions release/eval/base.jsonl
python recipe.py score --test-file release/data/test.jsonl --predictions release/eval/adapter.jsonl
```

## 实测结果

在单张 RTX 4090 上，用 480 条合成训练日志微调两轮，共 120 个优化器步。微批量为 4、梯度累积为 2，训练耗时 47 分 31 秒，训练阶段峰值显存为 7,943 MiB allocated、10,936 MiB reserved。实测环境使用 PyTorch 2.9.0、CUDA 12.8、Transformers 4.57.6、PEFT 0.19.1、bitsandbytes 0.49.2、Accelerate 1.10.1 和 flash-linear-attention 0.5.2。

两组使用同一份 4-bit NF4 底座、相同提示和贪心解码，在同一组 96 条留出日志上评测。基座评测时禁用 adapter。严格评分将格式无效的输出计为错误。

| 指标 | 基座 | QLoRA |
| --- | ---: | ---: |
| 合规 JSON 输出率 | 35.42% | 100.00% |
| 类别准确率 | 35.42% | 97.92% |
| 类别 Macro-F1 | 47.85% | 97.91% |
| 证据行完全匹配率 | 27.08% | 100.00% |
| 证据行 F1 | 54.55% | 100.00% |
| 类别和证据联合完全匹配率 | 27.08%（26/96） | 97.92%（94/96） |

微调模型的两条分类错误来自同一种显存不足模板，模型都找到了正确证据行，但将故障归为 CUDA 运行时错误。留出集包含 12 种与训练集分离的故障模板，结果适用于这组生成日志，真实生产日志的表现仍待验证。

使用固定 revision 的官方 tokenizer 核对了全部 648 条样本，最长训练序列为 245 tokens，最长输入连同生成预算为 296 tokens。数据生成、模板隔离、JSON 解析、证据评分和提示语掩码的六项测试通过。

## AI 使用说明

使用 AI 辅助整理错误分类、编写合成日志模板与测试。通过模板拆分检查、手工核对的评分反例及官方 tokenizer 验证生成代码。训练数据使用合成日志，结果以实际运行产物为准。
