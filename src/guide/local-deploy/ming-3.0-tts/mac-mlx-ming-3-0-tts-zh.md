---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.5
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---
##### Copyright 2026 Ant Group.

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

# Ming-3.0-tts on Apple Silicon Mac (MLX-Audio) 部署指南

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
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" alt="ModelScope" /></a>
  </td>
  <td>
    <a target="_blank" href="https://x.com/AntLingAGI"><img src="https://img.shields.io/badge/X-@AntLingAGI-000000?style=flat-square&logo=x" alt="X" /></a>
  </td>
  <td>
    <a target="_blank" href="https://discord.com/invite/GNaQc8WC5T"><img src="https://img.shields.io/badge/Discord-Ling_Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
  </td>
</table>

<br><br>

> [!NOTE]
> 在 GitHub 网页端浏览 `.ipynb` 时，`<audio>` 内嵌播放器会被自动过滤；如需在网页端直接播放全部试听样本，可通过 [nbviewer 在线阅览本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb) 或在本地 JupyterLab 中打开。

Ming-3.0-tts 是开源多语种语音合成系列，包含 0.5B Dense 型号（`Ming-3.0-tts-0.5b`）与 7.9B 总参 / 1.3B 激活 MoE 型号（`Ming-3.0-tts-tiny`），支持中英及多语种合成、零样本音色克隆、自然语言风格控制、方言与情绪调节，其中 `tiny` 版本支持多说话人播客对话。

本指南演示在 Apple Silicon Mac 上通过 `mlx-audio` 部署与调用 `Ming-3.0-tts`（输出 44.1 kHz 单声道音频）。`Ming-3.0-tts-tiny` 的 MLX 权重内置原生 CAMPPlus 声纹编码器（`0.5B` 克隆模式直接基于参考音频与参考文本），推理过程均不依赖 PyTorch、FLA 或 ONNX Runtime。

---

### 设备内存门槛与量化选型矩阵

全精度版本置顶列出；量化版仅对语言主干做低比特压缩，声学解码模块与 MoE 路由器保持浮点精度。

| 模型与量化规格 | MLX 权重仓库 | 推荐统一内存 | 适用 Mac 设备 |
| :--- | :--- | :--- | :--- |
| Ming-3.0-tts-tiny BF16 | `mlx-community/Ming-3.0-tts-tiny-bf16` | ≥ 24 GB | MacBook Pro 24GB / 36GB / 48GB+ |
| Ming-3.0-tts-tiny 8-bit | `mlx-community/Ming-3.0-tts-tiny-8bit` | ≥ 16 GB | MacBook Pro 16GB / 24GB / 48GB |
| Ming-3.0-tts-tiny 4-bit | `mlx-community/Ming-3.0-tts-tiny-4bit` | ≥ 12 GB | MacBook Air / Pro 16GB+ |
| Ming-3.0-tts-0.5B BF16 | `mlx-community/Ming-3.0-tts-0.5B-bf16` | ≥ 8 GB | 全系 Apple Silicon Mac (含 16GB) |

> [!TIP]
> 环境要求：
> - macOS + Apple Silicon 芯片，Python 3.11 或 3.12，`mlx-audio >= 0.6.1`；
> - 推荐使用 `uv` 创建独立虚拟环境，避免触发系统 Python 的 PEP 668 限制；
> - 如处于国内网络环境，可在终端设置 `export HF_ENDPOINT=https://hf-mirror.com`，或通过 `modelscope download --model mlx-community/Ming-3.0-tts-tiny-8bit --local_dir ./models/Ming-3.0-tts-tiny-8bit` 预先下载权重，后续将 `--model`、`load()` 与 HTTP 请求中的 `model` 替换为本地目录路径即可；
> - `mlx_audio.server` 依赖可选扩展 `mlx-audio[server]`，默认监听端口 `8000`。

+++

### 步骤 1: 准备 Python 虚拟环境与安装 mlx-audio

检查并安装 `uv`，创建 Python 3.12 虚拟环境，安装 `mlx-audio[server]` 与测试所需的音频读写及 HTTP 客户端库：

```{code-cell}
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U "mlx-audio[server]" soundfile requests
```

检查当前环境中的 `mlx` 与 `mlx-audio` 版本（`mlx` 模块不暴露 `__version__` 属性，需通过 `importlib.metadata` 读取）：

```{code-cell}
!source .venv/bin/activate && python -c "import importlib.metadata as m; print('mlx:', m.version('mlx'), 'mlx-audio:', m.version('mlx-audio'))"
```

典型运行输出：

```text
mlx: 0.32.5 mlx-audio: 0.6.11
```

+++

### 步骤 2: 选择量化规格并运行 CLI 快速验证

首次运行命令会自动下载权重（实测磁盘占用：`tiny` BF16 约 17 GB，8-bit 约 9.9 GB，4-bit 约 6.2 GB，`0.5B` BF16 约 2.8 GB）。下载耗时较长，需要耐心等待。CLI 通过 `--output_path` 指定输出目录，通过 `--file_prefix` 指定文件名前缀，生成 `<output_path>/<file_prefix>_000.wav`。

#### 选项 A：Ming-3.0-tts-tiny BF16 全精度版（推荐 24GB / 48GB Mac）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-tiny-bf16 \
  --text "傍晚的风从山口吹过来，远处的云慢慢染成了金色。" \
  --voice 灵小柔 \
  --output_path outputs \
  --file_prefix tts_tiny_bf16
```

#### 选项 B：Ming-3.0-tts-tiny 8-bit 量化版（适合 16GB 至 48GB Mac，兼顾内存占用与音质）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-tiny-8bit \
  --text "傍晚的风从山口吹过来，远处的云慢慢染成了金色。" \
  --voice 灵小柔 \
  --output_path outputs \
  --file_prefix tts_tiny_8bit
```

#### 选项 C：Ming-3.0-tts-tiny 4-bit 量化版（16GB 内存受限设备）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-tiny-4bit \
  --text "Hello from Ming three running locally on Apple Silicon." \
  --voice US_James \
  --output_path outputs \
  --file_prefix tts_tiny_4bit
```

#### 选项 D：Ming-3.0-tts-0.5B BF16 轻量版（16GB 最低占用，不支持多说话人播客）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-0.5B-bf16 \
  --text "傍晚的风从山口吹过来，远处的云慢慢染成了金色。" \
  --voice 灵小柔 \
  --output_path outputs \
  --file_prefix tts_05b_bf16
```

典型运行输出（以选项 B 为例）：

```text
Text: 傍晚的风从山口吹过来，远处的云慢慢染成了金色。
Voice: 灵小柔
Speed: 1.0x
Language: en
Audio successfully generated and saving as: outputs/tts_tiny_8bit_000.wav
```

+++

### 步骤 3: 验证主要功能（Python SDK 与本地 HTTP 服务）

下面以 `mlx-community/Ming-3.0-tts-tiny-8bit` 为例（可根据内存替换为 `-bf16` 或 `-4bit`），依次验证预置音色、零样本音色克隆、自然语言风格控制、多说话人播客以及 OpenAI 兼容 HTTP 接口。若改用 `Ming-3.0-tts-0.5B-bf16`，支持预置音色、副语言标签（如 `[Sigh]`、`[Laughter]`）以及基于 `ref_audio` 与 `ref_text` 的克隆，不含方言与双人播客任务。

#### 步骤 3.1: 预置音色合成与内置音色分类

`Ming-3.0-tts` 内置音色（`ip` 任务，不绑定参考说话人声纹，不可传入参考音频）分为四类，完整目录见官方 [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)：

- 常规中文音色（33 个）：如女声 `灵小柔`、`灵小安`、`灵小萌`、`灵朵儿`、`灵小棠`、`灵小芸`，男声 `灵楷`、`灵小锋`、`灵小川`、`灵宇`、`灵朗`、`悟空`、`皮六` 等；
- 角色 IP 音色（8 个）：如 `康熙王朝_康熙`、`西游记_唐僧`、`水浒传_武松`、`雍正王朝_雍正` 等；
- 带情感后缀中文音色（49 组基础声线，200 余个 `<名称>_<情感>` 变体）：情感后缀覆盖 `高兴`、`悲伤`、`生气`、`惊讶`、`恐惧`、`厌恶`、`中性`（各声线支持子集不同），如 `灵惜梦_高兴`、`灵晓声_悲伤`、`灵阅川_生气`、`灵妙音_惊讶`、`灵心恬_中性`；
- 英文音色：`US_James`、`US_Emma`、`UK_George`、`UK_Charlotte`、`US_Stella`。

加载模型并验证常规中英文音色、带情感后缀音色及角色音色，使用 `soundfile` 检查输出采样率与有效时长：

```{code-cell}
from pathlib import Path
import numpy as np
import soundfile as sf
from mlx_audio.tts import load
from mlx_audio.audio_io import write

MODEL_ID = "mlx-community/Ming-3.0-tts-tiny-8bit"
OUT_DIR = Path("outputs/ming_tts_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = load(MODEL_ID, strict=True)

cases = [
    ("zh_lingxiaorou.wav", "傍晚的风从山口吹过来，远处的云慢慢染成了金色。", "灵小柔"),
    ("en_us_james.wav", "The evening breeze moved through the trees and turned the clouds gold.", "US_James"),
    ("ip_lingximeng_happy.wav", "所有测试都顺利通过了，我们终于可以把这个好消息告诉大家！", "灵惜梦_高兴"),
    ("ip_wukong.wav", "各位听众朋友们大家好，今天咱们来讲讲怎么在本地把语音模型跑起来。", "悟空"),
]

for filename, text, voice in cases:
    result = next(model.generate(text, voice=voice, seed=42))
    out_path = OUT_DIR / filename
    write(str(out_path), result.audio, result.sample_rate)
    data, sr = sf.read(out_path)
    rms = float(np.sqrt(np.mean(np.square(data))))
    duration_s = len(data) / sr
    print(f"file={out_path} | sample_rate={sr} | duration_s={duration_s:.2f} | rms={rms:.4f}")
```

典型测试结果：

```text
file=outputs/ming_tts_verify/zh_lingxiaorou.wav | sample_rate=44100 | duration_s=4.48 | rms=0.0723
file=outputs/ming_tts_verify/en_us_james.wav | sample_rate=44100 | duration_s=3.84 | rms=0.0446
file=outputs/ming_tts_verify/ip_lingximeng_happy.wav | sample_rate=44100 | duration_s=5.52 | rms=0.0721
file=outputs/ming_tts_verify/ip_wukong.wav | sample_rate=44100 | duration_s=6.64 | rms=0.0612
```

本机实测内置音色试听样本（JupyterLab / nbviewer 中可直接播放，或在 GitHub 点击音频链接下载试听）：

| 音色与类别 | 试听与音频文件 |
| :--- | :--- |
| 中文常规音色（`灵小柔`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/preset-zh-lingxiaorou.mp3"></audio><br>[preset-zh-lingxiaorou.mp3](../../../resources/assets/ming-3.0-tts/preset-zh-lingxiaorou.mp3) |
| 英文常规音色（`US_James`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/preset-en-us-james.mp3"></audio><br>[preset-en-us-james.mp3](../../../resources/assets/ming-3.0-tts/preset-en-us-james.mp3) |
| 带情感后缀音色（`灵惜梦_高兴`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/preset-ip-lingximeng-happy.mp3"></audio><br>[preset-ip-lingximeng-happy.mp3](../../../resources/assets/ming-3.0-tts/preset-ip-lingximeng-happy.mp3) |
| 角色 IP 音色（`悟空`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/preset-ip-wukong.mp3"></audio><br>[preset-ip-wukong.mp3](../../../resources/assets/ming-3.0-tts/preset-ip-wukong.mp3) |

#### 步骤 3.2: 参考语音合成、副语言标签与风格控制

`mlx-audio` 读取参考音频时，文件路径支持 WAV、MP3、FLAC、OGG（以及其他由 ffmpeg 解码的格式），立体声会自动混为单声道并分别重采样至 44.1 kHz（供 AudioVAE）与 16 kHz（供 CAMPPlus）；也支持直接传入 44.1 kHz 的 `mx.array` / NumPy 数组，或预计算的 192 维 `spk_emb`。

如果手头只有本地视频，可以用 `ffmpeg` 截取其中 5 至 8 秒无配乐的清晰人声片段作为参考音频（注意去掉末尾长静音，并手写或转写对应的准确文本 `ref_text`）：

```bash
ffmpeg -y -i input.mp4 -ss 00:00:05 -t 6 -vn -ac 1 -ar 44100 outputs/ming_tts_verify/ref_clip.wav
```

不同任务模式对参考音频、参考文本和控制参数的约束严格互斥，整理如下：

| 任务 (`task`) | 参考音频 (`ref_audio` / `spk_emb`) | 参考文本 (`ref_text`) | 控制参数与可选值 |
| :--- | :--- | :--- | :--- |
| `ip`（默认） | 禁止传入 | 禁止传入 | `voice`（内置音色名） |
| `seed` / `clone` | 必传 | 必传且需准确匹配 | `lang_code="zh"` 或 `"en"`（支持中英跨语种克隆） |
| `multilingual` | 必传 | 必传 | `lang_code`：`de`、`es`、`fr`、`ko`、`ja` |
| `paralinguistic` | `tiny` 必传；`0.5B` 可选 | `tiny` 必传 | `lang_code="zh"` / `"en"` + 14 个行内副语言标签 |
| `emotion` | 必传 | 禁止传入 | `emotion`：`happy`、`sad`、`angry`、`neutral`、`surprised`、`fearful`、`disgusted` |
| `dialect` | 必传 | 禁止传入 | `dialect`：`cantonese`（广粤话）、`sichuanese`（川渝话） |
| `basic` | 必传 | 禁止传入 | 必须同时传齐 `speed`（`慢速/中速/快速`）、`pitch`（`低/中/高`）、`volume`（`低/中/高`） |
| `voice_design` | 禁止传入 | 禁止传入 | `style`（中文音色描述，支持自由描述、角色扮演或结构化属性） |
| `freeform` | 默认不传（`tiny` 可选） | 禁止传入 | `instruct`（自然语言风格指令） |
| `podcast`（仅 `tiny`） | 必传等长列表（≥ 2 人） | 必传等长列表 | 正文每行以 `speaker_1:`、`speaker_2:` 开头 |

支持的 14 个行内副语言标签（区分大小写，必须保留方括号，可插入中英文文本任意位置）：

`[Breathing]`、`[Cough]`、`[Sigh]`、`[Laughter]`、`[Uhm]`、`[Surprise-ah]`、`[Surprise-oh]`、`[Dissatisfaction-hnn]`、`[Confirmation-en]`、`[Question-ei]`、`[Question-ah]`、`[Question-en]`、`[Question-oh]`、`[Question-huh]`

下面演示参考语音克隆（含跨语种）、副语言标签、情绪/基础属性/方言控制以及文字音色设计（可直接将 `ref_wav` 与 `ref_text` 替换为上面用 `ffmpeg` 切出的自定义参考音频与文本）：

```{code-cell}
ref_wav = str(OUT_DIR / "zh_lingxiaorou.wav")
ref_text = "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"

# 1. 零样本音色克隆 (seed / clone，支持同语种或跨语种 lang_code="en"/"zh")
res_clone = next(model.generate(
    "周末打算去郊区摘草莓，顺便在山脚下喝杯手冲咖啡，晒晒太阳。",
    ref_audio=ref_wav,
    ref_text=ref_text,
    lang_code="zh",
    seed=42,
))
write(str(OUT_DIR / "clone_zh.wav"), res_clone.audio, res_clone.sample_rate)

# 2. 行内副语言标签 (paralinguistic，tiny 需提供 ref_audio 与 ref_text)
res_para = next(model.generate(
    "[Sigh]逛了一下午早市腿都酸了，[Laughter]不过买到了刚出炉的桂花糕还是超开心。",
    task="paralinguistic",
    ref_audio=ref_wav,
    ref_text=ref_text,
    lang_code="zh",
    seed=42,
))
write(str(OUT_DIR / "paralinguistic_zh.wav"), res_para.audio, res_para.sample_rate)

# 3. 情绪控制 (emotion，注意不可传入 ref_text)
res_emotion = next(model.generate(
    "太好啦，阳台那盆栀子花今天早上终于开出第一朵了！",
    ref_audio=ref_wav,
    emotion="happy",
    seed=42,
))
write(str(OUT_DIR / "emotion_happy.wav"), res_emotion.audio, res_emotion.sample_rate)

# 4. 语速 / 音高 / 音量控制 (basic，必须传齐三项，不可传入 ref_text)
res_basic = next(model.generate(
    "快拿伞快拿伞，阳台刚晒好的被子眼看就要被雷阵雨淋湿啦！",
    task="basic",
    ref_audio=ref_wav,
    speed="快速",
    pitch="中",
    volume="高",
    seed=42,
))
write(str(OUT_DIR / "basic_fast.wav"), res_basic.audio, res_basic.sample_rate)

# 5. 方言控制 (dialect，注意不可传入 ref_text)
res_dialect = next(model.generate(
    "今日天气几好，我哋食完饭一齐去海边行下啦。",
    ref_audio=ref_wav,
    dialect="cantonese",
    seed=42,
))
write(str(OUT_DIR / "dialect_yue.wav"), res_dialect.audio, res_dialect.sample_rate)

# 6. 音色设计 (voice_design，不传参考音频)
res_design = next(model.generate(
    "深秋的清晨，薄雾沿着山谷缓缓散开，远处的松林在第一缕阳光里醒来。",
    style="成熟沉稳的男性纪录片旁白，吐字清晰，节奏舒缓，语气理性而有厚度。",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.2,
    sigma=0.2,
    max_tokens=160,
    seed=108,
))
write(str(OUT_DIR / "voice_design_zh.wav"), res_design.audio, res_design.sample_rate)

# 7. 自然语言风格控制 (freeform)
res_freeform = next(model.generate(
    "Today feels like a clear and quiet morning by the harbor.",
    instruct="A calm young woman speaking clear English at a steady pace.",
    seed=42,
))
write(str(OUT_DIR / "freeform_en.wav"), res_freeform.audio, res_freeform.sample_rate)

for name in [
    "clone_zh.wav",
    "paralinguistic_zh.wav",
    "emotion_happy.wav",
    "basic_fast.wav",
    "dialect_yue.wav",
    "voice_design_zh.wav",
    "freeform_en.wav",
]:
    data, sr = sf.read(OUT_DIR / name)
    print(f"file={name} | sample_rate={sr} | duration_s={len(data) / sr:.2f}")
```

典型测试结果：

```text
file=clone_zh.wav | sample_rate=44100 | duration_s=5.04
file=paralinguistic_zh.wav | sample_rate=44100 | duration_s=5.84
file=emotion_happy.wav | sample_rate=44100 | duration_s=5.20
file=basic_fast.wav | sample_rate=44100 | duration_s=4.64
file=dialect_yue.wav | sample_rate=44100 | duration_s=4.48
file=voice_design_zh.wav | sample_rate=44100 | duration_s=7.52
file=freeform_en.wav | sample_rate=44100 | duration_s=3.04
```

参考语音合成、副语言标签与风格控制试听样本：

| 验证能力 | 试听与音频文件 |
| :--- | :--- |
| 零样本音色克隆（中文） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/clone-zh.mp3"></audio><br>[clone-zh.mp3](../../../resources/assets/ming-3.0-tts/clone-zh.mp3) |
| 副语言标签（`[Sigh]` / `[Laughter]`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/paralinguistic-zh.mp3"></audio><br>[paralinguistic-zh.mp3](../../../resources/assets/ming-3.0-tts/paralinguistic-zh.mp3) |
| 14 副语言标签全集（前半：呼吸/咳嗽/叹气/笑声/犹豫/惊讶） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/paralinguistic-all14-part1.mp3"></audio><br>[paralinguistic-all14-part1.mp3](../../../resources/assets/ming-3.0-tts/paralinguistic-all14-part1.mp3) |
| 14 副语言标签全集（后半：不满/肯定/五类疑问） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/paralinguistic-all14-part2.mp3"></audio><br>[paralinguistic-all14-part2.mp3](../../../resources/assets/ming-3.0-tts/paralinguistic-all14-part2.mp3) |
| 方言控制（粤语） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dialect-cantonese.mp3"></audio><br>[dialect-cantonese.mp3](../../../resources/assets/ming-3.0-tts/dialect-cantonese.mp3) |
| 音色设计（沉稳男性纪录片旁白） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/voice-design-narrator.mp3"></audio><br>[voice-design-narrator.mp3](../../../resources/assets/ming-3.0-tts/voice-design-narrator.mp3) |

##### 多语种与宽音色真实人声克隆实测（CC0 / Public Domain 参考素材）

为了验证 `Ming-3.0-tts-tiny` 在不同性别、年龄、基频跨度与语种上的零样本音色迁移能力，下面全部采用 Wikimedia Commons 上经接口核验的 CC0 1.0 或 Public Domain（含 LibriVox）公开人声作为参考音频，覆盖从 107 Hz 男低音到 231 Hz 清亮高音女声以及 1933 年生高龄沙哑男声共 9 种音色，横跨德、西、中、法、加泰罗尼亚、日、英七种语言。

调用方式与上面的 `seed` / `multilingual` 一致：同语种德、西、法、日语合成传入 `task="multilingual"` 并指定对应 `lang_code`（`de` / `es` / `fr` / `ja`）；中英合成或跨语种克隆传入 `task="seed"` 与目标 `lang_code`（`zh` / `en`），建议配合 `cfg_scale=1.8`、`ddpm_steps=20`、`temperature=0.25`、`sigma=0.20`，并在切分参考音频时保持完整句界、去掉末尾静音以防提前截断：

```{code-cell}
import urllib.request

def get_cc0_ref(asset_name: str) -> str:
    for candidate in (
        Path("../../../resources/assets/ming-3.0-tts") / asset_name,
        Path("resources/assets/ming-3.0-tts") / asset_name,
    ):
        if candidate.exists():
            return str(candidate)
    dst = OUT_DIR / asset_name
    if not dst.exists():
        url = f"https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/{asset_name}"
        urllib.request.urlretrieve(url, dst)
    return str(dst)

# 以德语男低音（Public Domain）跨语种合成中文与同语种合成德语为例
ref_de_bass = get_cc0_ref("cc0-ref-de-bass.mp3")
ref_de_text = "Abschiedskomplimente der Chineser, von Georg Christoph Lichtenberg."

res_de_zh = next(model.generate(
    "深秋傍晚的山谷安静极了，松针落在石阶上，空气里带着淡淡的潮湿木香。",
    task="seed",
    ref_audio=ref_de_bass,
    ref_text=ref_de_text,
    lang_code="zh",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.25,
    sigma=0.20,
    seed=42,
))
write(str(OUT_DIR / "clone_de_bass_zh.wav"), res_de_zh.audio, res_de_zh.sample_rate)

res_de_de = next(model.generate(
    "Im Herbst färben sich die Ahornblätter am Waldrand tiefrot und golden.",
    task="multilingual",
    ref_audio=ref_de_bass,
    ref_text=ref_de_text,
    lang_code="de",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.25,
    sigma=0.20,
    seed=42,
))
write(str(OUT_DIR / "clone_de_bass_de.wav"), res_de_de.audio, res_de_de.sample_rate)
```

以下为 9 组宽音色与多语种参考人声的原声与克隆对比试听（按参考音色基频由低到高排列）：

| 音色特征与参考基频 | 原声参考（CC0 / PD） | 克隆合成效果（同语种 / 跨语种） | 任务与目标语种 |
| :--- | :--- | :--- | :--- |
| 超低音德语男声（107 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-de-bass.mp3"></audio><br>[cc0-ref-de-bass.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-de-bass.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-de-bass-de.mp3"></audio><br>[cc0-clone-de-bass-de.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-de-bass-de.mp3)<br><audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-de-bass-zh.mp3"></audio><br>[cc0-clone-de-bass-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-de-bass-zh.mp3) | 上：`multilingual` 德语（107 Hz）<br>下：`seed` 跨语种中文（101 Hz） |
| 自然温润华语男声（116 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"></audio><br>[cc0-ref-zh-edmund.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-zh-edmund-en.mp3"></audio><br>[cc0-clone-zh-edmund-en.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-zh-edmund-en.mp3) | `seed` 跨语种英语（131 Hz） |
| 浑厚低音西语旁白（121 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-es-deep.mp3"></audio><br>[cc0-ref-es-deep.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-es-deep.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-es-deep-es.mp3"></audio><br>[cc0-clone-es-deep-es.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-es-deep-es.mp3) | `multilingual` 西班牙语（122 Hz） |
| 清亮中音法语男声（136 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-fr-benoit.mp3"></audio><br>[cc0-ref-fr-benoit.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-fr-benoit.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-fr-benoit-fr.mp3"></audio><br>[cc0-clone-fr-benoit-fr.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-fr-benoit-fr.mp3) | `multilingual` 法语（142 Hz） |
| 高龄沙哑男声（1933 年生，加泰罗尼亚语） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-ca-elder.mp3"></audio><br>[cc0-ref-ca-elder.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-ca-elder.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-ca-elder-zh.mp3"></audio><br>[cc0-clone-ca-elder-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-ca-elder-zh.mp3) | `seed` 跨语种中文（保留老年沙哑音质） |
| 轻柔舒缓日语女声（195 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-ja-udhr-female.mp3"></audio><br>[cc0-ref-ja-udhr-female.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-ja-udhr-female.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-ja.mp3"></audio><br>[cc0-clone-ja-udhr-ja.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-ja.mp3)<br><audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-zh.mp3"></audio><br>[cc0-clone-ja-udhr-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-zh.mp3) | 上：`multilingual` 日语（192 Hz）<br>下：`seed` 跨语种中文（207 Hz） |
| 明快活泼年轻英语音色（220 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-en-nicky.mp3"></audio><br>[cc0-ref-en-nicky.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-en-nicky.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-en-nicky-zh.mp3"></audio><br>[cc0-clone-en-nicky-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-en-nicky-zh.mp3) | `seed` 跨语种中文（232 Hz） |
| 生动绘本英语女声（220 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-en-pooh.mp3"></audio><br>[cc0-ref-en-pooh.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-en-pooh.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-en-pooh-zh.mp3"></audio><br>[cc0-clone-en-pooh-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-en-pooh-zh.mp3) | `seed` 跨语种中文（216 Hz） |
| 清亮高音德语女声（231 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-de-rebekka.mp3"></audio><br>[cc0-ref-de-rebekka.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-de-rebekka.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-de-rebekka-de.mp3"></audio><br>[cc0-clone-de-rebekka-de.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-de-rebekka-de.mp3) | `multilingual` 德语（256 Hz） |

上述参考音频的原始出处与开源许可清单如下，均可直接二次分发与复现：

- `cc0-ref-de-bass.mp3`：Public Domain (LibriVox)，来源 [File:LibriVox - Lichtenberg Abschieds Complimente der Chineser.ogg](https://commons.wikimedia.org/wiki/File:LibriVox_-_Lichtenberg_Abschieds_Complimente_der_Chineser.ogg)
- `cc0-ref-zh-edmund.mp3`：CC0 1.0，来源 [File:Edmund Yeo - voice - ch 150127 1828.wav](https://commons.wikimedia.org/wiki/File:Edmund_Yeo_-_voice_-_ch_150127_1828.wav)
- `cc0-ref-es-deep.mp3`：CC0 1.0，来源 [File:Intro Gran Colombia spanish article.wav](https://commons.wikimedia.org/wiki/File:Intro_Gran_Colombia_spanish_article.wav)
- `cc0-ref-fr-benoit.mp3`：CC0 1.0，来源 [File:Voix de Benoît Prieur.ogg](https://commons.wikimedia.org/wiki/File:Voix_de_Beno%C3%AEt_Prieur.ogg)
- `cc0-ref-ca-elder.mp3`：CC0 1.0，来源 [File:ArturBlascoGiné(veu).ogg](https://commons.wikimedia.org/wiki/File:ArturBlascoGin%C3%A9%28veu%29.ogg)
- `cc0-ref-ja-udhr-female.mp3`：Public Domain，来源 [File:Universal Declaration of Human Rights-jpn-Art1.ogg](https://commons.wikimedia.org/wiki/File:Universal_Declaration_of_Human_Rights-jpn-Art1.ogg)
- `cc0-ref-en-nicky.mp3`：CC0 1.0，来源 [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)
- `cc0-ref-en-pooh.mp3`：Public Domain (LibriVox)，来源 [File:LibriVox - Winnie-the-Pooh (1926) 01.mp3](https://commons.wikimedia.org/wiki/File:LibriVox_-_Winnie-the-Pooh_%281926%29_01.mp3)
- `cc0-ref-de-rebekka.mp3`：CC0 1.0，来源 [File:Rebekka Reinhard - voice - de.flac](https://commons.wikimedia.org/wiki/File:Rebekka_Reinhard_-_voice_-_de.flac)

#### 步骤 3.3: 双人播客对话合成（仅 Ming-3.0-tts-tiny 支持）

先生成第二位参考说话人（`灵楷`），再以 `task="podcast"` 合成一段关于「煎鸡蛋要做几分熟」的多轮双人播客对话。脚本每行需以 `speaker_1:`、`speaker_2:` 开头，且参考音频列表顺序与说话人编号一一对应：

```{code-cell}
ref_wav_2 = str(OUT_DIR / "zh_lingkai.wav")
ref_text_2 = "早起做一顿热腾腾的早餐，是一天里最舒服的时刻。"
res_spk2 = next(model.generate(ref_text_2, voice="灵楷", seed=42))
write(ref_wav_2, res_spk2.audio, res_spk2.sample_rate)

podcast_script = (
    " speaker_1:你早上煎鸡蛋一般煎到几分熟呀？\n"
    " speaker_2:我肯定是全熟派，蛋白边缘要煎出一点金黄焦脆，蛋黄也得完全凝固才踏实。\n"
    " speaker_1:哎呀全熟多可惜，七分熟溏心蛋才是灵魂好不好，筷子一戳蛋液拌进热米饭里绝了。\n"
    " speaker_2:可要是火候差两秒，蛋白还滑溜溜的没熟透，吃起来总觉得心里发慌。\n"
    " speaker_1:那教你一招，锅里加一小勺清水盖锅盖焖二十秒，蛋白全熟还能留住流心。\n"
    " speaker_2:听起来还真不错，明天早上我照你的办法试一次，要是好吃我就改投溏心派。\n"
)

res_podcast = next(model.generate(
    podcast_script,
    task="podcast",
    ref_audio=[ref_wav, ref_wav_2],
    ref_text=[ref_text, ref_text_2],
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.2,
    max_tokens=750,
    seed=108,
))
write(str(OUT_DIR / "podcast_zh.wav"), res_podcast.audio, res_podcast.sample_rate)
data, sr = sf.read(OUT_DIR / "podcast_zh.wav")
print(f"file=podcast_zh.wav | sample_rate={sr} | duration_s={len(data) / sr:.2f}")
```

典型测试结果：

```text
file=podcast_zh.wav | sample_rate=44100 | duration_s=34.32
```

双人播客试听样本（`灵小柔` + `灵楷`，六轮讨论「煎鸡蛋要做几分熟」）：

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/podcast-zh-duo.mp3"></audio> · [podcast-zh-duo.mp3](../../../resources/assets/ming-3.0-tts/podcast-zh-duo.mp3)

#### 步骤 3.4: 启动本地 OpenAI 兼容 HTTP 服务并调用验证

`mlx_audio.server` 以前台常驻模式运行，并按请求中的 `model` 字段按需加载模型。请在单独的终端窗口执行以下命令启动服务：

```bash
source .venv/bin/activate
python -m mlx_audio.server --host 127.0.0.1 --port 8000
```

服务就绪后，通过 `POST /v1/audio/speech` 请求合成音频（设置 `response_format` 为 `wav` 以保留无损 44.1 kHz 输出）：

```{code-cell}
import requests
import soundfile as sf
from pathlib import Path

resp = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "mlx-community/Ming-3.0-tts-tiny-8bit",
        "input": "本地语音合成服务已就绪，正在返回无损音频流。",
        "voice": "灵小柔",
        "response_format": "wav",
        "seed": 42,
    },
    timeout=180,
)
resp.raise_for_status()

http_wav = Path("outputs/ming_tts_verify/http_speech.wav")
http_wav.write_bytes(resp.content)
data, sr = sf.read(http_wav)
print(f"status={resp.status_code} | bytes={len(resp.content)} | sample_rate={sr} | duration_s={len(data) / sr:.2f}")
```

典型测试结果：

```text
status=200 | bytes=374012 | sample_rate=44100 | duration_s=4.24
```

#### 步骤 3.5: 参数调优和「不自然的金属音」消除

`Ming-3.0-tts` 采用连续潜变量自回归 + DiT Flow Matching 架构，默认采样参数为 `cfg_scale=2.0, temperature=0.0, sigma=0.25, ddpm_steps=10`。当 `temperature=0.0` 时，Flow Matching 中的 SDE 随机项 `sigma * sqrt(temperature) * sqrt(|dt|) * noise` 恒为 0，整条扩散轨迹退化为确定性 ODE，因此默认听感稳定但多 Take 随机性与情绪幅度偏克制。

不同目标场景需要反向调整 `cfg_scale` 与 `temperature`：

| 目标场景 | 推荐参数组合 | 关键做法与实测边界 |
| :--- | :--- | :--- |
| 日常朗读 / 稳定播报 | `cfg_scale=2.0, temperature=0.0, sigma=0.25, ddpm_steps=10` | 确定性 ODE，RTF 约 0.53，兼顾生成速度与稳定度 |
| 强情绪爆发 / 戏剧张力 | `cfg_scale=2.8~3.5, temperature=0.8~1.2, sigma=0.30~0.35, ddpm_steps=20~25` | 优先用 `freeform` + `ref_audio` 替代固定 7 种情绪的 `emotion` 模式（`emotion` 仅依赖 192 维静态声纹向量）；`cfg_scale >= 4.5` 会过饱和产生高频啸叫 |
| 轻声耳语 / 气音朗读（去金属音） | `BF16` + `cfg_scale=1.6~1.8, temperature=0.0~0.3, sigma=0.20, ddpm_steps=20` | 必须调低 `cfg_scale`，避免音量较轻的气声偏离 AudioVAE 正常的声学分布范围；在文本停顿处加入省略号 `……` 引导慢速换气 |

如果要在轻声耳语中叠加 `[Breathing]` / `[Sigh]` / `[Laughter]` 副语言标签，或合成其他语种（日/韩/法/英）的轻声耳语，可以分两步来做：先在较低的 `cfg_scale`（`cfg_scale=1.8, temperature=0.0`）下用 `voice_design` 生成一段没有金属杂音的轻声耳语，裁掉末尾 0.35 秒停顿，再把这段音频和对应文本作为 `ref_audio`、`ref_text` 传入 `task="paralinguistic"` 或跨语种模式。不要把较高 `cfg_scale`（`>= 2.7`）下生成的音频再次当作参考音频，否则原音频里 8 kHz 附近残留的细微尖锐杂音会在后续生成中越放越大，听出明显金属感。

低能量轻声耳语偶尔会让 `stop_head` 漏检而留下尾段静音或杂音，建议配合裁掉尾段静音与 0.35 秒余弦淡出：

```{code-cell}
import numpy as np
import soundfile as sf

def save_clean_whisper(path, audio, sr=44100, max_gap_s=1.8):
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    win = int(sr * 0.1)
    nf = len(wav) // win
    if nf > 10:
        rms_arr = np.array([np.sqrt(np.mean(wav[i*win:(i+1)*win]**2)) for i in range(nf)])
        act = rms_arr > 0.004
        speech_seen = silent_run = 0
        cut = nf
        for i, is_active in enumerate(act):
            if is_active:
                speech_seen += 1
                silent_run = 0
            elif speech_seen >= 20:
                silent_run += 1
                if silent_run >= int(max_gap_s / 0.1):
                    cut = i - silent_run + 4
                    break
        last_act = np.where(act[:cut])[0]
        if len(last_act) > 0:
            wav = wav[:min(cut, int(last_act[-1]) + 5) * win]
    fade = min(int(sr * 0.35), len(wav) // 4)
    if fade > 0:
        wav[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
    sf.write(str(path), wav, sr)
    return len(wav) / sr

# 1. 在较低 cfg_scale 下生成干净的女声轻声耳语，用作后续参考（建议使用 BF16 权重，气声更细腻）
whisper_style = (
    "一位年轻女性在安静的图书馆里用很轻的耳语声说话，音量压低、带柔和气音、语速偏慢，"
    "避免打扰周围看书的人。"
)
master_text = "嘘……图书馆里大家都在专心看书……我们小声点聊……刚才那本植物图鉴就放在三楼靠窗的书架上……"
res_master = next(model.generate(
    master_text,
    style=whisper_style,
    cfg_scale=1.8,
    temperature=0.0,
    sigma=0.20,
    ddpm_steps=20,
    max_tokens=260,
    seed=42,
))
master_path = OUT_DIR / "whisper_master_zh.wav"
dur_master = save_clean_whisper(master_path, res_master.audio, res_master.sample_rate)

# 裁去末尾静音，得到用于副语言与跨语种轻声耳语的参考音频
d_m, sr_m = sf.read(master_path)
tight_ref = OUT_DIR / "whisper_master_tight.wav"
sf.write(str(tight_ref), d_m[:-int(0.35 * sr_m)], sr_m)

# 2. 轻声耳语 + 副语言（安静旧书店场景）
res_breath = next(model.generate(
    "[Breathing]小声点……[Sigh]走了半天总算找到这家藏在巷子里的旧书店了……先别说话……听听窗外的雨声……",
    task="paralinguistic",
    ref_audio=str(tight_ref),
    ref_text=master_text,
    lang_code="zh",
    cfg_scale=1.8,
    temperature=0.25,
    sigma=0.20,
    ddpm_steps=20,
    max_tokens=280,
    seed=108,
))
dur_breath = save_clean_whisper(OUT_DIR / "whisper_para_breath.wav", res_breath.audio, res_breath.sample_rate)

# 3. 轻声耳语跨语种日语（林间观鸟场景）
res_ja = next(model.generate(
    "しーっ……静かに見て……池のほとりの枝に……青いカワセミが止まっているよ……",
    ref_audio=str(tight_ref),
    ref_text=master_text,
    lang_code="ja",
    cfg_scale=1.8,
    temperature=0.25,
    sigma=0.20,
    ddpm_steps=20,
    max_tokens=260,
    seed=108,
))
dur_ja = save_clean_whisper(OUT_DIR / "whisper_ja.wav", res_ja.audio, res_ja.sample_rate)

print(f"master={dur_master:.2f}s | breath={dur_breath:.2f}s | ja={dur_ja:.2f}s")
```

典型测试结果（`Ming-3.0-tts-tiny-bf16`）：

```text
master=9.30s | breath=9.00s | ja=6.50s
```

轻声耳语实测与去金属音对比试听样本：

| 场景与参数对照 | 试听与音频文件 |
| :--- | :--- |
| 去金属音前对照：日语观鸟轻声耳语（`cfg=2.8, temp=0.9, steps=10`，带明显高频金属感） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-demetal-before-v1.mp3"></audio><br>[whisper-demetal-before-v1.mp3](../../../resources/assets/ming-3.0-tts/whisper-demetal-before-v1.mp3) |
| 去金属音后：日语观鸟轻声耳语（`cfg=1.8, temp=0.25, steps=20`，高频金属感消除） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-ja-v2.mp3"></audio><br>[whisper-ja-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-ja-v2.mp3) |
| 中文女声轻声耳语（用作参考音频，图书馆悄悄话，`cfg=1.8, temp=0.0, steps=20`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-zh-female-v2.mp3"></audio><br>[whisper-zh-female-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-zh-female-v2.mp3) |
| 中文林间观鸟轻声耳语（`cfg=1.8, temp=0.25, steps=20`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-zh-birdwatching-v2.mp3"></audio><br>[whisper-zh-birdwatching-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-zh-birdwatching-v2.mp3) |
| 男声博物馆看画轻声耳语（`cfg=1.6, temp=0.0, steps=20`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-zh-male-v2.mp3"></audio><br>[whisper-zh-male-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-zh-male-v2.mp3) |
| 安静旧书店轻声耳语 + 副语言（`[Breathing]` + `[Sigh]`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-para-breath-v2.mp3"></audio><br>[whisper-para-breath-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-para-breath-v2.mp3) |
| 英文林间观察松鼠轻声耳语（`cfg=1.8, temp=0.25, steps=20`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-en-nature-v2.mp3"></audio><br>[whisper-en-nature-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-en-nature-v2.mp3) |

+++

### 步骤 4: 性能测速与峰值内存基准

使用统一文本在独立子进程中分别测量 4 个规格的模型加载耗时、热态生成耗时（预热 1 次后连续测量 3 次取均值）、生成音频时长、实时率（`RTF = generation_time_s / audio_duration_s`，小于 1.0 表示快于实时播放）以及 MLX 峰值显存/内存占用（按 GiB 计，独立进程可避免跨模型缓存干扰）：

```{code-cell}
import subprocess
import sys

TEST_MODELS = [
    "mlx-community/Ming-3.0-tts-tiny-bf16",
    "mlx-community/Ming-3.0-tts-tiny-8bit",
    "mlx-community/Ming-3.0-tts-tiny-4bit",
    "mlx-community/Ming-3.0-tts-0.5B-bf16",
]

BENCH_SNIPPET = r'''
import sys, time
import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model

repo = sys.argv[1]
prompt = "傍晚的风从山口吹过来，远处的云慢慢染成了金色，街灯一盏接一盏地亮了起来。"

mx.reset_peak_memory()
t0 = time.perf_counter()
model = load_model(repo)
load_s = time.perf_counter() - t0

# 预热 1 次消除首次编译抖动
_ = list(model.generate(text="预热测试。", voice="灵小柔"))
mx.synchronize()

runs = []
for _ in range(3):
    t1 = time.perf_counter()
    res = list(model.generate(text=prompt, voice="灵小柔"))[0]
    mx.synchronize()
    gen_s = time.perf_counter() - t1
    wav = np.asarray(res.audio, dtype=np.float32)
    audio_s = len(wav) / res.sample_rate
    runs.append((gen_s, audio_s, gen_s / audio_s))

peak_gib = mx.get_peak_memory() / (1024 ** 3)
avg_gen = sum(r[0] for r in runs) / len(runs)
avg_aud = sum(r[1] for r in runs) / len(runs)
avg_rtf = sum(r[2] for r in runs) / len(runs)
print(
    f"model={repo} | load_s={load_s:.2f} | gen_s={avg_gen:.2f} | "
    f"audio_s={avg_aud:.2f} | rtf={avg_rtf:.3f} | peak_mem_gib={peak_gib:.2f}"
)
'''

for repo in TEST_MODELS:
    subprocess.run([sys.executable, "-c", BENCH_SNIPPET, repo], check=True)
```

典型运行输出（Apple M5 Pro / 48 GB 统一内存，`Python 3.12.14`，`mlx 0.32.5`，`mlx-audio 0.6.11`）：

```text
model=mlx-community/Ming-3.0-tts-tiny-bf16 | load_s=3.40 | gen_s=3.78 | audio_s=6.75 | rtf=0.560 | peak_mem_gib=17.06
model=mlx-community/Ming-3.0-tts-tiny-8bit | load_s=1.92 | gen_s=3.61 | audio_s=6.72 | rtf=0.537 | peak_mem_gib=10.18
model=mlx-community/Ming-3.0-tts-tiny-4bit | load_s=1.48 | gen_s=3.36 | audio_s=6.64 | rtf=0.505 | peak_mem_gib=6.50
model=mlx-community/Ming-3.0-tts-0.5B-bf16 | load_s=1.17 | gen_s=1.94 | audio_s=6.67 | rtf=0.290 | peak_mem_gib=2.95
```

实测基准汇总表（Apple M5 Pro 48 GB，预热后 3 次均值，统一文本 44.1 kHz 输出）：

| 模型与量化 | 磁盘占用 | 加载耗时 (s) | 生成耗时 (s) | 音频时长 (s) | RTF | 峰值内存 (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ming-3.0-tts-tiny BF16 | 17 GB | 3.40 | 3.78 | 6.75 | 0.560 | 17.06 |
| Ming-3.0-tts-tiny 8-bit | 9.9 GB | 1.92 | 3.61 | 6.72 | 0.537 | 10.18 |
| Ming-3.0-tts-tiny 4-bit | 6.2 GB | 1.48 | 3.36 | 6.64 | 0.505 | 6.50 |
| Ming-3.0-tts-0.5B BF16 | 2.8 GB | 1.17 | 1.94 | 6.67 | 0.290 | 2.95 |

+++

### 步骤 5: 高级使用技巧与音色创作场景

> [!TIP]
> 关于跨硬件的语气控制、提示词写法、副语言标签、长文本稳定合成以及 Do's / Don'ts，请参阅对应模型的使用与提示词指南：[Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../../model-usage/ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb) 与 [Ming-3.0-tts-0.5B 使用与提示词指南](../../model-usage/ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb)。

完成常规部署后，结合 `Ming-3.0-tts-tiny` 内置的原生 MLX CAMPPlus 声纹编码器（192 维向量）、7.9B MoE 的自然语言风格理解能力以及 AudioVAE 的声学续写机制，可以覆盖四类音色创作场景。对于超出神经人声模型自由度的特殊质感（例如科幻机械音、复古收音机、卡通升调小精灵），还可以先生成基础音色、叠加 `ffmpeg` DSP 后处理，再把处理后的音频作为参考做音色模仿，从而把特殊音色直接固定下来重复使用。

| 创作目标 | 推荐实现路径 | 声道与表现力特点 |
| :--- | :--- | :--- |
| 同一角色切换说话风格（傲娇、冷艳御姐、猫娘、方言） | 预置音色的参考声纹 `spk_emb`（不传 `ref_text`）+ `task="freeform"` 或 `emotion`/`dialect`/`basic` | 保留原声辨识度，大幅改写情绪、气声、语速与演法；物理声道年龄和性别保持稳定 |
| 混合多种音色，无需微调即可合成新的人声声线 | 两位预置音色的 192 维 `spk_emb` 做保持 L2 范数不变的线性插值 + `task="freeform"` | 支持连续滑块平滑过渡性别与质感，或混合出全新角色声线 |
| 创建和固定跨年龄或跨性别的全新音色 | 去掉 `spk_emb`，先用 `task="voice_design"` 用文字描述生成基础声线，再提取 `spk_emb` 存为 `.npy` | 不再受原参考人声的音高与年龄限制（实测基频可横跨 82 Hz 至 441 Hz），保存后可像官方预设一样重复调用 |
| 通过音色后处理扩展自由度并固定音色 | 先生成基础音色 → `ffmpeg` DSP 后处理（金属/电台/升调）→ 作为 `ref_audio` + `ref_text` 做 `task="seed"` 音色模仿 | 借助 AudioVAE 声学续写直接将后处理质感迁移到任意新台词，无需每句重复做 DSP |

#### 步骤 5.1: 基于预设音色调整人设与演法（`spk_emb` + `freeform`，不传 `ref_text`）

当希望保留某位预置角色（如 `灵小柔`、`灵楷`、`悟空`）的基础声线，同时大幅改写角色语气或风格时，应先生成一段中性参考音频并提取 192 维 `spk_emb`，随后仅传 `spk_emb`（不传 `ref_text`，避免 AudioVAE 延续参考音频原有的语速和情绪）配合 `task="freeform"` 的自由描述。

实测验证：以 `灵小柔`（基准中位基频 235.8 Hz）为例，保持同一声纹向量不变，可稳定切换为傲娇二次元少女、慢速冷艳御姐、带 `[Sigh]` 气声的娇憨猫娘、川渝方言，或用 `task="basic"`/`"emotion"` 精确调控基频（`pitch="高"` 升至 277.4 Hz，`emotion="恐惧"` 降至 163.3 Hz）。

```{code-cell}
from pathlib import Path
from mlx_audio.tts.utils import load_model
from mlx_audio.audio_io import write

tts = load_model("mlx-community/Ming-3.0-tts-tiny-8bit")
OUT_ADV = Path("outputs/ming_tts_advanced")
OUT_ADV.mkdir(parents=True, exist_ok=True)

# 1. 生成预置音色的中性参考音频（无需手动准备外部素材）
anchor_text = "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"
anchor = next(tts.generate(text=anchor_text, task="ip", voice="灵小柔", cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=42))
anchor_wav = OUT_ADV / "base_lingxiaorou.wav"
write(str(anchor_wav), anchor.audio, anchor.sample_rate)

# 2. 同一参考声纹 + 不同 freeform 角色调整词（只传 ref_audio 抽取 spk_emb，不传 ref_text）
personas = [
    (
        "va_tsundere.wav",
        "哼！我才不是特意等你的呢，只是刚好顺路多买了一杯奶茶而已，你要不要喝随你便啦！",
        "夸张鲜明的日漫二次元傲娇少女声优，音调清脆偏高、语速较快、前半句气鼓鼓嘴硬、后半句略带害羞起伏",
    ),
    (
        "va_queen.wav",
        "哦？就凭你们这点微末本事，也敢闯进我的领地？真是……令人发笑的无知呢。",
        "音调刻意压低、带着慵懒危险气息与高傲轻蔑压迫感的动漫反派御姐女王声优，语速从容、尾音戏谑上挑",
    ),
    (
        "catgirl.wav",
        "喵呜~ [Sigh] 你今天怎么才回来呀，我趴在窗台上晒太阳都等困了，快给我开罐头嘛，喵~",
        "慵懒撒娇、音调软糯上扬、带着轻柔气声与小猫咪般娇憨黏人尾音的二次元萌宠猫娘声线",
    ),
]
for fname, line, style_desc in personas:
    res = next(tts.generate(
        text=line,
        task="freeform",
        ref_audio=str(anchor_wav),
        instruct=style_desc,
        cfg_scale=1.7,
        ddpm_steps=20,
        temperature=0.35,
        sigma=0.30,
        seed=42,
    ))
    write(str(OUT_ADV / fname), res.audio, res.sample_rate)
    print(f"saved {fname} | dur={res.audio_duration}")
```

实机试听对比（均为同一 `灵小柔` 参考声纹，由 `Ming-3.0-tts-tiny-8bit` 合成）：

| 角色演法调整 | 试听与音频文件 |
| :--- | :--- |
| `灵小柔` 声纹 + 傲娇二次元少女声优 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/morph-va-tsundere.mp3"></audio><br>[morph-va-tsundere.mp3](../../../resources/assets/ming-3.0-tts/morph-va-tsundere.mp3) |
| `灵小柔` 声纹 + 冷艳反派御姐声优 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/morph-va-queen.mp3"></audio><br>[morph-va-queen.mp3](../../../resources/assets/ming-3.0-tts/morph-va-queen.mp3) |
| `灵小柔` 声纹 + 撒娇气声猫娘（含 `[Sigh]`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/morph-catgirl.mp3"></audio><br>[morph-catgirl.mp3](../../../resources/assets/ming-3.0-tts/morph-catgirl.mp3) |

#### 步骤 5.2: 高级用法：混合多种音色

CAMPPlus 输出的 `spk_emb` 是 192 维浮点向量。对两位不同预置音色的向量做保持 L2 范数不变的线性插值（`alpha * v1 + (1 - alpha) * v2`），即可在不做任何模型微调的前提下，连续调节男女声倾向或混合出全新的原创角色声线。

实测将 `灵小柔`（235.8 Hz）与 `灵楷`（108.1 Hz）按 `0.75 / 0.50 / 0.25` 连续混合，声音依次从清亮女声过渡到柔和中性声，再跨越性别边界变为比原 `灵楷` 更轻盈的年轻男声；将 `0.5 灵楷 + 0.5 悟空` 叠加江湖说书人调整词，则产出辨识度很高的武侠评书老生音色。

```{code-cell}
import numpy as np
from mlx_audio.tts.models.lingv3_tts.speaker import SPEAKER_SUBPATH, SpeakerEncoder

# 借助模型目录内置的原生 MLX CAMPPlus 编码器提取 192 维声纹向量
spk_enc = SpeakerEncoder(tts._speaker_path if hasattr(tts, "_speaker_path") else Path(tts.config.model_path) / SPEAKER_SUBPATH)

# 先为 灵楷、悟空 各生成一段中性参考音频（复用上一步的 base_lingxiaorou.wav）
for vname, fname in [("灵楷", "base_lingkai.wav"), ("悟空", "base_wukong.wav")]:
    r_base = next(tts.generate(text=anchor_text, task="ip", voice=vname, cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=42))
    write(str(OUT_ADV / fname), r_base.audio, r_base.sample_rate)

emb_rou = spk_enc(str(OUT_ADV / "base_lingxiaorou.wav"), 44100)
emb_kai = spk_enc(str(OUT_ADV / "base_lingkai.wav"), 44100)
emb_wukong = spk_enc(str(OUT_ADV / "base_wukong.wav"), 44100)

def l2_blend(e1, e2, alpha: float):
    v1 = np.asarray(e1, dtype=np.float32).reshape(-1)
    v2 = np.asarray(e2, dtype=np.float32).reshape(-1)
    v = alpha * v1 + (1.0 - alpha) * v2
    norm = np.linalg.norm(v)
    if norm > 1e-8:
        target_norm = alpha * np.linalg.norm(v1) + (1.0 - alpha) * np.linalg.norm(v2)
        v = v / norm * target_norm
    return v.tolist()

# 1. 连续滑块：灵小柔 <-> 灵楷（0.75 / 0.50 / 0.25）
slider_text = "傍晚六点半，路边烤红薯的香味飘了半条街，晚霞把整条小巷都染暖了。"
for alpha in (0.75, 0.50, 0.25):
    res_s = next(tts.generate(
        text=slider_text,
        task="freeform",
        spk_emb=l2_blend(emb_rou, emb_kai, alpha),
        instruct="自然平稳、清晰温和的普通话讲述",
        cfg_scale=1.7, ddpm_steps=20, temperature=0.25, sigma=0.25, seed=42,
    ))
    write(str(OUT_ADV / f"blend_slider_{int(alpha * 100)}.wav"), res_s.audio, res_s.sample_rate)

# 2. 跨角色混合：0.5 灵楷 + 0.5 悟空 + 江湖说书老人
res_story = next(tts.generate(
    text="列位看官且听好咯！话分两头，单表那风雪夜里，独行大侠纵身跃上城楼，好一番惊天动地！",
    task="freeform",
    spk_emb=l2_blend(emb_kai, emb_wukong, 0.50),
    instruct="沧桑豪迈、略带沙哑与抑扬顿挫戏腔的古代茶馆江湖老说书人",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.35, sigma=0.30, seed=42,
))
write(str(OUT_ADV / "blend_wuxia_storyteller.wav"), res_story.audio, res_story.sample_rate)
```

混合音色实机试听样本：

| 插值比例与组合 | 试听与音频文件 |
| :--- | :--- |
| 连续滑块 75% `灵小柔` + 25% `灵楷`（清亮偏柔女声） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/blend-slider-75.mp3"></audio><br>[blend-slider-75.mp3](../../../resources/assets/ming-3.0-tts/blend-slider-75.mp3) |
| 连续滑块 25% `灵小柔` + 75% `灵楷`（清亮年轻男声） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/blend-slider-25.mp3"></audio><br>[blend-slider-25.mp3](../../../resources/assets/ming-3.0-tts/blend-slider-25.mp3) |
| 角色混合 50% `灵楷` + 50% `悟空` + 江湖说书老人 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/blend-wuxia-storyteller.mp3"></audio><br>[blend-wuxia-storyteller.mp3](../../../resources/assets/ming-3.0-tts/blend-wuxia-storyteller.mp3) |

#### 步骤 5.3: 高级用法：创建和固定音色

实测对照表明，传入参考声纹 `spk_emb` 时，声带年龄难以发生根本变化（例如用 `灵小柔` 的基础声线演四岁幼儿仍停留在 242.3 Hz）。如果需要从头生成年龄或性别差异较大的声线（例如高龄老人、幼儿，或音高与原参考说话人明显不同的角色），正确流程是先去掉 `spk_emb`，用 `task="voice_design"` 生成满意的参考音频，再从这段音频中提取 CAMPPlus 声纹向量存为 `.npy` 文件，此后即可作为自定义预设音色长期复用。

```{code-cell}
# 1. 无声纹束缚，用 voice_design 彻底重塑声道（建议收敛 temperature=0.2 与合理 max_tokens 防尾段拖音）
res_grandpa = next(tts.generate(
    text="孩子们啊，这都多少年过去了，我还清楚地记得村口那棵老槐树。",
    task="voice_design",
    style="八十多岁极度苍老的老年男性，嗓音沙哑干涩、声音微微颤抖、语速缓慢",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, max_tokens=200, seed=42,
))
write(str(OUT_ADV / "design_grandpa.wav"), res_grandpa.audio, res_grandpa.sample_rate)

res_toddler = next(tts.generate(
    text="妈妈妈妈你看！天上那朵云好像一只大棉花糖呀，我们去滑滑梯吧！",
    task="voice_design",
    style="四岁天真可爱的小朋友幼儿，音调很高、奶声奶气、稚嫩清脆的童声",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, max_tokens=200, seed=42,
))
write(str(OUT_ADV / "design_toddler.wav"), res_toddler.audio, res_toddler.sample_rate)

# 2. 提取并持久化自定义新预设声纹，后续跨句复用
toddler_emb = spk_enc(str(OUT_ADV / "design_toddler.wav"), res_toddler.sample_rate)
np.save(OUT_ADV / "custom_toddler_spk.npy", np.asarray(toddler_emb, dtype=np.float32))

# 3. 长期复用该自定义预设音色并叠加新情绪
reused = next(tts.generate(
    text="太好啦，我们现在就出发吧！",
    task="freeform",
    spk_emb=np.load(OUT_ADV / "custom_toddler_spk.npy").tolist(),
    instruct="开心雀跃、充满期待的语气",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=42,
))
write(str(OUT_ADV / "custom_toddler_reuse.wav"), reused.audio, reused.sample_rate)
```

纯 `voice_design` 创建音色试听样本：

| 创建的声道与实测基频 | 试听与音频文件 |
| :--- | :--- |
| 高龄老人男声（中位基频 F0 82.0 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/design-grandpa-82hz.mp3"></audio><br>[design-grandpa-82hz.mp3](../../../resources/assets/ming-3.0-tts/design-grandpa-82hz.mp3) |
| 四岁幼儿童声（中位基频 F0 441.0 Hz） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/design-toddler-441hz.mp3"></audio><br>[design-toddler-441hz.mp3](../../../resources/assets/ming-3.0-tts/design-toddler-441hz.mp3) |

#### 步骤 5.4: 高级用法：通过音色后处理，扩展自由度并固定音色

对于超出神经人声模型自由度的非标准音色（例如科幻金属电子机器人、老式窄带收音机播音员、大幅升调的卡通小精灵），可以走三步流程：先生成基础音色 → 用 `ffmpeg` DSP 加上目标声学质感（并裁去尾段静音）→ 把处理后的音频与对应文本作为 `(ref_audio, ref_text)` 传入 `task="seed"` 做音色模仿。

因为 `task="seed"` 会直接将参考音频编码进 AudioVAE 的声学潜变量上下文，实测不仅能把机器人金属谐振、复古收音机窄带滤波和 1.28 倍升调小精灵声线稳定迁移到全新台词上，还相当于把这段后处理后的音频「固定」成了一个可反复调用的参考音色文件，后续生成新句子无需再重复执行 `ffmpeg`：

```{code-cell}
import subprocess
import numpy as np
import soundfile as sf

def trim_tail(in_wav, out_wav, thresh=0.008):
    data, sr = sf.read(in_wav)
    if data.ndim > 1:
        data = data.mean(axis=1)
    idx = np.where(np.abs(data) > thresh)[0]
    if len(idx) > 0:
        data = data[: min(len(data), int(idx[-1]) + int(0.08 * sr))]
    sf.write(str(out_wav), data, sr)

# 示例 1：科幻机械机器人（平直机械腔 -> FFmpeg 金属滤波 -> task="seed" 模仿说新台词）
rob_ref_text = "一号气象站播报。今日气压平稳，傍晚预计有小雨，出行请携带雨具。"
r_rob_base = next(tts.generate(
    text=rob_ref_text,
    task="freeform",
    spk_emb=emb_kai,
    instruct="冰冷毫无感情、像老式电子合成语音和机械机器人一样，音调极度平直呆板、一字一顿无任何情绪起伏",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.25, sigma=0.25, seed=42,
))
write(str(OUT_ADV / "dsp_robot_raw.wav"), r_rob_base.audio, r_rob_base.sample_rate)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", str(OUT_ADV / "dsp_robot_raw.wav"),
    "-af", "highpass=f=220,lowpass=f=3600,flanger=delay=4:depth=2:speed=2.5:regen=45,aecho=0.8:0.88:18:0.45",
    str(OUT_ADV / "dsp_robot_ref.wav"),
])
r_rob_cloned = next(tts.generate(
    text="二号温室提醒。多肉植物土壤偏干，建议明天清晨补充适量水分。",
    task="seed",
    lang_code="zh",
    ref_audio=str(OUT_ADV / "dsp_robot_ref.wav"),
    ref_text=rob_ref_text,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "dsp_robot_cloned.wav"), r_rob_cloned.audio, r_rob_cloned.sample_rate)

# 示例 2：复古收音机广播员（播音腔 -> FFmpeg 窄带压缩 -> task="seed" 模仿说新台词）
rad_ref_text = "各位听众朋友傍晚好，欢迎收听晚间海滨气象与生活广播。"
r_rad_base = next(tts.generate(
    text=rad_ref_text,
    task="voice_design",
    style="沉稳清晰的老式电台新闻播音男声，咬字端正、语速适中",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "dsp_radio_raw.wav"), r_rad_base.audio, r_rad_base.sample_rate)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", str(OUT_ADV / "dsp_radio_raw.wav"),
    "-af", "highpass=f=450,lowpass=f=2400,acompressor=threshold=-20dB:ratio=4,volume=1.3",
    str(OUT_ADV / "dsp_radio_ref.wav"),
])
r_rad_cloned = next(tts.generate(
    text="明天清晨海风轻柔，能见度良好，很适合沿着海岸线骑行散步。",
    task="seed",
    lang_code="zh",
    ref_audio=str(OUT_ADV / "dsp_radio_ref.wav"),
    ref_text=rad_ref_text,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "dsp_radio_cloned.wav"), r_rad_cloned.audio, r_rad_cloned.sample_rate)

# 示例 3：升调森林小精灵（活泼女声 -> FFmpeg 升调 1.28 倍并裁尾 -> task="seed" 模仿说新台词）
elf_ref_text = "快看快看，树洞后面藏着一颗会发光的大橡果！"
r_elf_base = next(tts.generate(
    text=elf_ref_text,
    task="voice_design",
    style="活泼俏皮、清脆明亮的二次元少女声线，语调灵动欢快",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "dsp_elf_raw.wav"), r_elf_base.audio, r_elf_base.sample_rate)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", str(OUT_ADV / "dsp_elf_raw.wav"),
    "-af", "asetrate=44100*1.28,aresample=44100,atempo=0.78125",
    str(OUT_ADV / "dsp_elf_ref.wav"),
])
trim_tail(OUT_ADV / "dsp_elf_ref.wav", OUT_ADV / "dsp_elf_ref_tight.wav")
r_elf_cloned = next(tts.generate(
    text="嘘，小声点，别把正在草丛里打盹的小刺猬吵醒啦！",
    task="seed",
    lang_code="zh",
    ref_audio=str(OUT_ADV / "dsp_elf_ref_tight.wav"),
    ref_text=elf_ref_text,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.2, seed=108,
))
write(str(OUT_ADV / "dsp_elf_cloned.wav"), r_elf_cloned.audio, r_elf_cloned.sample_rate)
```

三组「DSP 后处理参考音 → 直接音色模仿说新台词」实机对比试听（右侧合成音频均未再经过 `ffmpeg`）：

| 音色类型与后处理方式 | 经过后处理的参考音频 | 模型直接模仿出的全新台词 |
| :--- | :--- | :--- |
| 科幻机械机器人（金属 `flanger` + 带通） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dsp-robot-ref.mp3"></audio><br>[dsp-robot-ref.mp3](../../../resources/assets/ming-3.0-tts/dsp-robot-ref.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dsp-robot-cloned.mp3"></audio><br>[dsp-robot-cloned.mp3](../../../resources/assets/ming-3.0-tts/dsp-robot-cloned.mp3) |
| 复古收音机广播员（450–2400 Hz 窄带压缩） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dsp-radio-ref.mp3"></audio><br>[dsp-radio-ref.mp3](../../../resources/assets/ming-3.0-tts/dsp-radio-ref.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dsp-radio-cloned.mp3"></audio><br>[dsp-radio-cloned.mp3](../../../resources/assets/ming-3.0-tts/dsp-radio-cloned.mp3) |
| 升调森林小精灵（1.28× 升调 + 裁尾） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dsp-elf-ref.mp3"></audio><br>[dsp-elf-ref.mp3](../../../resources/assets/ming-3.0-tts/dsp-elf-ref.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dsp-elf-cloned.mp3"></audio><br>[dsp-elf-cloned.mp3](../../../resources/assets/ming-3.0-tts/dsp-elf-cloned.mp3) |

+++

### 步骤 6: 常见问题与运行调优

- 长文本输出被提前截断：`model.generate()` 默认上限为 250 个声学步（约 20 秒音频）。合成长段落或播客对话时需显式调大 `max_tokens`（或 `max_decode_steps`），整体需落在 4096 位置预算内。
- 参考音频克隆提前在约 1 秒处停止：若 `ref_audio` 末尾保留了较长静音或呼吸停顿，声学续写可能触发 `stop_head` 在最短步数（13 步，约 1.04 秒）提前结束；用 `ffmpeg` 裁掉尾段静音（或更换 `seed`）即可恢复完整合成。
- 参考音频包含背景音乐（BGM）：`seed` / `clone` 与 `podcast` 基于声学潜变量续写，若参考片段本身带有配乐，合成音频往往也会延续类似背景音乐；需要纯净人声时应优先选取无配乐的干声片段，或先做人声分离。
- 数字与英文缩写读法偏差：`mlx-audio` 直接将原始文本送入模型，未内置 FST 文本正则化。对日期、小数、符号或缩写有严格读法要求时，建议在输入前转为中文读音或英文完整拼写。
- 任务参数冲突报错：结构化控制参数按 `task` 严格互斥（例如 `dialect`、`emotion`、`basic` 不接受 `ref_text`）。单次请求只传递当前任务允许的字段。
- 16GB Mac 内存紧张：实测 `tiny-bf16` 峰值占用达 17.06 GiB，在 16GB 机型上会触发大量 Swap，建议改用 `tiny-8bit`（约 10.18 GiB）、`tiny-4bit`（约 6.50 GiB）或 `0.5B-bf16`（约 2.95 GiB）。
- 启动 HTTP 服务提示缺少 `uvicorn` 或 `fastapi`：默认安装的 `mlx-audio` 不包含 Web 服务依赖，需执行 `uv pip install -U "mlx-audio[server]"` 补装。
- 加载 `0.5B-bf16` 时控制台出现 `transformers` 类型提示：`You are using a model of type 'dense' to instantiate a model of type ''` 为配置字段告警，不影响实际音频合成。
- 合成音频出现金属音或高频齿音尖刺：经频谱实测与 AudioVAE `BF16` / `FP32` 对比排查，金属音主因不是 AudioVAE 本身，而是同时调高 `cfg_scale`（`>= 2.7`）与 `temperature`（`>= 0.8`）导致音量较轻的气声偏离 AudioVAE 正常的声学分布范围，或者把在较高 `cfg_scale` 下生成的音频再次当作 `ref_audio` 输入，使原音频里 8 kHz 附近的尖锐杂音在后续生成中越放越大。将参数调低到 `cfg_scale=1.6~1.8, temperature=0.0~0.3, ddpm_steps=20`，并改用真实录制的干声或在较低 `cfg_scale` 下生成的参考音频，即可消除金属音。
- 零样本克隆未能完全复刻特定说话人特殊的发音习惯（例如很重的送气爆破音，或带有明显地域特色的口音）：`Ming-3.0-tts` 的 AudioVAE 帧率为 12.5 Hz（80 ms / 帧），且 CAMPPlus 192 维声纹为时间平均池化，零样本模式擅长还原音色与宏观节奏，对持续仅 15 至 40 毫秒的辅音发音细节，容易被模型平滑成标准读音。若需深度复刻特定说话人的发音习惯，可在 CUDA 环境使用上游 `inclusionAI/Ming-3.0-tts` 仓库 `sft/` 提供的 LoRA / SFT 微调脚本对 `Ming-3.0-tts-0.5b` 做单人微调。
- 端口冲突：`mlx_audio.server` 默认监听 `8000`，若本地已有服务占用该端口，可在启动命令中修改 `--port 8081` 并同步调整客户端请求地址。
