# Ling-NetOps · 光接入网多轮排障

同一位客户报“光猫亮红灯”。只查到本户失光，能否断定入户光纤断了？在这个模拟网络中，还要看同一 PON 口下的其他终端。若几十台终端在同一分钟失光而邻口正常，排查方向就转向公共光路。

本 Recipe 用 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 做多轮监督微调。模型每轮输出一个 JSON 查询或终止诊断。Python 校验参数、执行只读模拟工具，并将结果以 tool 消息返回。训练和评测不需要网管账号、真实工单或教师模型 API。

**验证进度**　已在 CPU 上验证数据生成、规则回放、标签掩码逻辑和评分流程。单卡训练、真实 tokenizer 掩码、推理与模型对比待 GPU 验证。当前没有可下载的已训练适配器。

## 1. 在 CPU 上查看一次排查

在本目录执行。仅使用 Python 标准库，建议 Python 3.11。

```bash
bash run.sh check
python3 - <<'PY'
from itertools import islice
from netops import cases, episode
for case in islice(cases("test"), 2):
    trace = episode(case)
    for m in trace["messages"][1:]:
        print(m["role"], m["content"])
    print()
PY
```

上面的策略只读取已查到的观测。两个场景的报障和设备号相同，参考调用如下。

| 步骤 | 传入参数 | 第一例 | 第二例 |
|---|---|---|---|
| lookup | service，来自工单 | 返回 ONU、PON、OLT 编号 | 同左 |
| status | onu，来自 lookup | 离线，LOS | 同左 |
| peers | pon，来自 lookup | 同一分钟内 1 台离线 | 同口全部离线，邻口正常 |
| optics | onu，来自 lookup | 无光 | 无光 |
| diagnosis | 类别 | drop | feeder |

举例，查询同口状态时模型应生成类似 `{"name":"peers","arguments":{"pon":"OLT700/1/3"}}` 的 JSON。最终回答形如 `{"diagnosis":"drop"}`。错误的设备号、未知工具或多余参数会得到错误反馈并消耗调用次数。结果只反映本模拟网络中可以支持的故障范围，现场仍需物理检测确认断点。

## 2. 数据与判定规则

[下载规则示范数据 v1（ZIP）](https://github.com/ljh136123/ling-cookbook/raw/fc44d76ba1e6d4e74e22ed4b4860e99124a0146c/ling-netops-v1.zip) · [查看固定版本](https://github.com/ljh136123/ling-cookbook/blob/fc44d76ba1e6d4e74e22ed4b4860e99124a0146c/ling-netops-v1.zip)

压缩包 SHA-256 为 `d73be2b25dfbd088f660e8a1e09f0353603743b0ddac00a8c2b67783f3aed97c`。包含训练、验证、测试三份 JSONL 和校验清单。数据全部来自模拟环境，无客户记录或教师采样。默认流程也能从源码生成同一份数据。

[生成器、工具及证据规则](netops.py) 随代码一同发布。运行 `python3 recipe.py build` 生成 `data/{train,dev,test}.jsonl` 和带 SHA-256 的 manifest。每行只有 messages 列，依次包含 system、user、assistant、tool 等消息。训练时读取 train，按 dev 平均轨迹损失选择适配器。测试时从相同生成器重建环境，模型只接收当前对话。示例见 [examples.jsonl](examples.jsonl)。

| 集合 | 站点数 | 轨迹数 | 参考查询数 |
|---|---:|---:|---:|
| train | 100 | 800 | 3,000 |
| dev | 12 | 96 | 360 |
| test | 25 | 200 | 750 |

每个站点构造四对案例。每对共享工单、设备绑定和历史干扰，改变故障及对应的工具返回。不同集合的站点、业务号与报障措辞分开，模拟规则和工具定义共享。数据量表示合成轨迹数，独立措辞和拓扑的多样性有限。适用范围是固定工具集下的模拟排障，尚未验证真实运营商工单上的泛化能力。

| 对照 | 可用证据 |
|---|---|
| drop / feeder | 同口离线范围与光信号，分别表示单户和公共光路异常 |
| power / olt | 单户掉电事件，或跨端口离线且存在活动板卡告警 |
| auth / vlan | 当前认证被拒且配置一致，或业务 VLAN 与订单不符 |
| rate / unknown | 带宽模板与订单不符，或配置、认证和光信号均正常且现有工具无法定位 |

工具还包括 alarms(olt)、authlog(service)、profile(service)。训练示范由基于返回值的参考策略生成。已清除告警和历史认证失败可能误导模型。闭环评分只使用实际调用返回的有效观测，不要求与参考轨迹顺序完全一致。unknown 是证据覆盖不足时的保留结论。

## 3. 单卡训练

目标环境为 Linux x86-64、Python 3.11、支持 CUDA 12.6 版 PyTorch 的驱动、RTX 4090D 24 GB。建议为虚拟环境、模型快照和缓存预留 35 GB 以上可用空间。下载原始 BF16 权重约 15.8 GB，加载时再做 NF4 量化。脚本会在当前目录创建 .venv，使用 PyTorch 2.7.1 CUDA 12.6 以及 [requirements.txt](requirements.txt)。模型需要执行自定义 Python 代码，版本固定在 [config.json](config.json) 的 revision，运行前可[检查对应代码](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)。

```bash
# 可选，将模型缓存放在空间充足的持久盘
export HF_HOME="$HOME/autodl-tmp/hf-cache"
# 先用最长训练样本执行一次参数更新，并跑 8 个验证场景的基座推理
bash run.sh smoke
# 全流程包含 smoke、训练、验证子集对照和完整测试，可直接执行
bash run.sh full
```

第一次运行会联网从 PyTorch、PyPI 与 Hugging Face 下载依赖及模型。环境已准备好时，也可以分别执行以下命令。

```bash
source .venv/bin/activate
python recipe.py build
python recipe.py download
python recipe.py demo
python recipe.py smoke
python recipe.py train
python recipe.py demo --tuned
python recipe.py eval --split test
python recipe.py eval --split test --tuned
python recipe.py report --split test
```

[训练配置](config.json) 使用 NF4 双重量化和 BF16 计算。基座冻结，在匹配 q_proj、k_proj、v_proj、o_proj 后缀的层上训练 LoRA，rank 8，alpha 16。单条轨迹作为一个样本，逐轮依据官方模板构造标签，只有 assistant 的 JSON 与结束符参与损失。关闭思考模式，超过 2048 tokens 的训练样本直接报错。每 8 条轨迹更新一次，默认两轮。每轮验证后保存当前损失最低的适配器。

## 4. 如何读评测结果

基座和挂载适配器的模型使用相同的量化、提示词、工具、预算和贪心解码。每条测试轨迹都从初始工单重新开始。最多允许 7 次查询，之后还能提交一次最终判断。格式错误或重复调用同样消耗预算。

| 指标 | 分母与成功条件 |
|---|---|
| success | 全部案例中，诊断正确并且已获取所需证据的比例 |
| pair_success | 两个成员都成功的案例对占比 |
| mean_calls_success | 成功案例中平均查询次数，需结合成功率解读 |
| valid_rate | 所有实际查询尝试中，工具名与绑定参数均合法的比例 |
| tool_accuracy | 在参考查询前缀下，下一工具与参考一致的比例 |
| argument_accuracy | 已选对工具的参考前缀中，调用对象完整匹配的比例 |
| exact_call | 全部参考查询前缀中，工具和参数同时正确的比例 |

前三项及 valid_rate 来自模型自主运行。后面三项使用统一的参考历史，便于区分单步错误和此前错误的累积影响。有其他合理调用顺序时，单步分数可能较低。没有有效分母时显示 n/a。相同提示词的贪心输出在一次评测进程内复用。

- 查看主结果表 `runs/test-25/comparison.md`。仅调试用的 8 条验证案例保存在 `runs/dev-1/`。
- 检查 `runs/test-25/{base,tuned}/traces/` 的逐例轨迹和 `metrics.json` 的失败计数。模型自主查询的工具返回和诊断均保留。
- 最佳适配器保存在 `runs/train/adapter/`，训练记录在 `runs/train/log.jsonl`，环境记录在 `runs/environment.txt`。
- 评测中断后按相同参数重跑，已完成案例会从磁盘恢复。完整训练结束后重复运行会复用已完成的适配器。训练中断后不恢复优化器，重新训练前需先备份并移走 `runs/train/`。修改源码或配置后应另存整个 runs 目录再重跑。
- 若显存不足，先检查 GPU 占用并关闭其他实验。不要截断最后几轮诊断标签。缓存异常可在新实验中将 use_cache 设为 false，并对两种模型使用相同设置。

本目录不自动上传任何数据或权重。发布前需补充实测结果与适配器下载链接。参见 [AI 使用说明](AI_USAGE.md) 和 [Issue #11](https://github.com/inclusionAI/ling-cookbook/issues/11)。

## 5. 可选实验：用 DeepSeek Flash 收集训练轨迹

默认流程不调用外部服务。仅当需要比较不同示范来源时，在独立的实验目录运行下面的采样步骤。教师只能看到模拟训练工单和已执行的工具反馈。每个场景最多 7 次查询加一次终止决策，8 个场景至多请求 64 次，按服务商定价计费。脚本不自动重试。

教师采样只依赖 Python 标准库。下面以 [ZenMux 的 DeepSeek V4.1 Flash](https://zenmux.ai/deepseek/deepseek-v4.1-flash) 为例，通过 OpenAI 兼容的 Chat Completions 接口请求 JSON 对象，并设置 `reasoning.enabled=false`。请在 Bash 中交互输入该平台签发的密钥，勿写入项目文件。若使用 [DeepSeek 官方接口](https://api-docs.deepseek.com/quick_start/pricing/)，请同时切换为该平台签发的密钥、`https://api.deepseek.com` 和 `deepseek-flash`。

```bash
export TEACHER_BASE_URL=https://zenmux.ai/api/v1
export TEACHER_MODEL=deepseek/deepseek-v4.1-flash
(
  read -rsp 'Teacher API key: ' TEACHER_API_KEY
  echo
  export TEACHER_API_KEY
  python3 teacher.py --groups 1 --max-requests 64
)
NETOPS_TEACHER_FILE=data/teacher.json bash run.sh check
# 核对 data/manifest.json 中的 teacher 字段后再运行
NETOPS_TEACHER_FILE=data/teacher.json bash run.sh full
```

[采样脚本](teacher.py) 只保存已完成的整组动作。工具参数错误、重复查询、诊断错误或证据不足的示范均淘汰，保留相应的规则示范。构建数据时重放动作，从本地环境重新取得观测。模型别名、尝试数、通过数、实际改变的轨迹数分别记录在 model、attempted、accepted、changed 中。成功调用不保证产生不同示范。保留动作文件及 manifest 以复现实验。训练规模、验证集与测试集保持不变。重复采样时用 --output 指定新文件，并同步调整 NETOPS_TEACHER_FILE。
