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

    http://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# Ming-3.0-tts-tiny (7.9B) 使用与提示词指南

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
> 在 GitHub 网页端浏览 `.ipynb` 文件时，内嵌的 `<audio>` 播放器会被自动过滤。如果希望在网页端直接播放全部试听音频，可以通过 [nbviewer 在线查看本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb)，或者在本地 JupyterLab 中打开。

> [!TIP]
> 本指南记录的是一些常见的使用技巧与经验，并非适用于所有场景的唯一最佳实践。如果计划在正式工作中使用，可以在 [ant-ling.com](https://www.ant-ling.com/) 或 [maas.antdigital.com/models](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测，验证不同方案的效果。

本指南面向已经把 `Ming-3.0-tts-tiny (7.9B)` 跑起来的开发者，整理了在实际使用中调节音色、语气、停顿、跨语种克隆和长文本合成的实用方法。如果你还没有完成环境安装与部署，请先阅读 [Ming-3.0-tts-tiny (7.9B) 与 Ming-3.0-tts-0.5B 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb)。

---

## 第一部分：问题和背景

和纯文本大语言模型相比，语音合成模型的接口、提示词习惯和输出行为目前还没有那么标准。即使在同一个模型上，换一个说话人、换一种控制参数、或者把一段话从 30 个字拉长到 300 个字，最终听出来的效果都可能差别很大。为了在具体任务上拿到稳定的好效果，往往需要结合参考音频、提示词写法和采样参数多试几次。

`Ming-3.0-tts-tiny (7.9B)` 是一个总参数量约 7.9B、每次推理激活约 1.3B 参数的混合专家语音合成模型，支持多语种合成、零样本音色克隆、用自然语言设计音色、情绪和基础属性调节以及双人播客对话。

本指南基于以下模型与框架编写：

- 模型：`Ming-3.0-tts-tiny (7.9B)` 的 8-bit 量化版本（部分精度说明涉及 `Ming-3.0-tts-tiny (7.9B)` 的 BF16 全精度版本）
- 框架：`mlx-audio 0.6.11`（其他推理框架的接口名称和默认参数可能略有不同，下文涉及 `mlx-audio` 专属写法的地方会单独说明）

---

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

下面的表格按相同的使用场景一一对应列出，方便快速排查常见问题。

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 准备克隆用的参考音频 | 准备 5 到 10 秒、44.1 kHz 及以上的干净单人干声，语义完整、无截幅、无超过 1 秒内部静音，峰值在 -6 至 -3 dBFS，前后预留约 300 毫秒自然静音（不要补纯数字零） | 使用带背景音乐的低采样率片段、句中硬截断、削波或过轻的录音，或在末尾留下超过 1 秒的长静音 | 参考音频的底噪、截幅、语义残缺和静音长度都会直接影响续写质量。如果末尾留有超过 1 秒的长静音，音频可能在约 1 秒处提前截断；如果带背景音或低采样率，高频杂音会明显增加；如果 0 毫秒紧裁，句首有时会带出轻微杂音，保留约 300 毫秒自然留白更稳妥 |
| 希望做出明显的语气起伏，且不要求固定某一个人的声音 | 省略 `ref_audio` 和 `spk_emb`，直接用自然语言描述风格 | 一上来就绑定偏平淡的预置音色（例如 `灵小柔`），再强行塞入戏剧化很强的 `freeform` 指令 | 声纹向量会限制语气的起伏范围。如果绑定偏平淡的预置音色再要求大幅度起伏，声音会被拉回平稳朗读，变化很小；如果不传声纹，语气起伏会自然明显很多 |
| 希望准确保留音色的同时，对情绪和语气做细节微调 | 只传 `spk_emb`（或 `ref_audio`），同时不传 `ref_text`，并先按说话人测试哪种控制方式更有效 | 在 `emotion`、`basic`、`freeform` 中继续传入 `ref_text`，或者把所有说话人都硬套同一种控制方式 | `ref_text` 会让模型延续原录音的语速和情绪，而且不同说话人对控制方式的敏感度不同。如果继续传入 `ref_text`，新的情绪指令往往不起作用；如果选错了控制方式，语气变化也会很弱 |
| 克隆某段录音的音色，并希望保留原来的情绪和语速 | 直接准备一段 5 到 10 秒、本身就带有目标情绪和语速的干净录音，用 `task="seed"` 继续生成 | 拿一段语速很快、能量很高的录音，试图靠文字指令把它压成慢速温柔的睡前语气 | 模型对特征强烈的参考音频惯性很大。如果试图用文字把高能量参考强行拉往相反方向，生成结果通常会被原声带回，听起来不够自然 |
| 编写风格提示词 | 先测试不加提示词的普通合成；需要调整时写简短具体的描述，中文正文也可以优先试试英文提示词 | 在一次请求里塞入很长的段落，或者写「请保持音色不要换人」这类约束模型行为的元指令 | 简洁具体的描述更容易被模型准确执行，中文正文下英文风格提示词通常更稳定。如果塞入过多长段约束或元指令，反而容易干扰生成效果 |
| 停顿与局部发声 | 用标准的中文逗号、句号和双省略号 `……` 控制停顿，用官方提供的 14 个区分大小写的半角方括号标签 | 自己编写 `[Pause]`、`[停顿]`、`(laughter)`、`（压低声音）` 或 SSML 标签 | 词表里没有未登记的标签。如果自行编写括号说明，模型会把 `[Pause]`、`（压低声音）` 等文字直接念出来，或者直接忽略 |
| 输入文本中的换行与分段 | 在输入模型前去掉正文中的所有换行符 `\n`，改成句号或逗号 | 在一段正文中间保留换行符 | 换行符会干扰 `Ming-3.0-tts-tiny (7.9B)` 的停止判断。如果正文中留有换行符，音频可能会在约 1.2 秒处被提前截断 |
| 克隆音色并朗读长文本 | 按逗号和句号拆分成每段约 16 到 38 字的短句，每一段都只固定传入最初的那一段原始参考音频 | 把整篇几百字的文章一次性传入 `task="seed"`，或者把上一段刚生成的音频拼回 `ref_audio` 里再次输入 | 单次生成有默认长度上限，且模型会逐段放大参考音频里的微小偏差。如果一次性传入全文，容易在约 20 秒处被截断或拖出很长的静音；如果把上一段生成音频拼回参考，后半段会越说越快甚至变声 |
| 没有参考音频，用文字描述朗读长文本 | 先用 `voice_design` 生成第一句并检查它是否正常，再让后面的所有短句都固定参考这第一句 | 每一段都只传文字风格描述，不提供任何音频参考 | 缺少音频参考时，模型每次生成都会重新随机确定说话人。如果每段只传文字描述，听起来会像每一段都在换人说话 |
| 跨语种复刻音色 | 优先用于中文参考音转英文或日语；若用外语参考音读多句中文，先生成一句干净的中文再作为后续段落的固定参考 | 直接拿日语或英语参考音去分段续写几十句中文而不做处理 | 跨语种效果在不同方向上并不对称，外语参考结尾到中文开头的过渡容易重复触发。如果用外语参考直接逐段生成中文，每段开头容易出现奇怪的过渡音 |
| 降低声音里的尖锐金属音 | 使用 `cfg_scale=1.6~1.8`，或者在运行时让 `cfg` 从 2.4 按余弦衰减到 1.2 | 同时把 `cfg_scale`（大于等于 2.7）和 `temperature`（大于等于 0.8）调得很高，或把高 `cfg` 生成的音频反复作为参考 | 过高的采样参数会让较轻的气声失真。如果把高参数生成的音频反复作为参考，高频（约 8 kHz 附近）的尖锐杂音会越来越明显 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 从零设计一个全新的音色，合成语音，并加入情感起伏等调整。 | 参考音频：不传 `ref_audio` 和 `spk_emb`<br>选择任务：`task="freeform"` 或 `task="voice_design"`<br>提示词：写清年龄、性别、音色质感和说话节奏 |
| 用预置音色做日常朗读，在合适的位置加入叹气、笑声或停顿。 | 参考音频：无需提供<br>选择任务：`task="ip"`<br>正文写法：直接插入标准标点和官方 14 个标签 |
| 保留某位预置音色，同时做出较强的情绪或语气起伏。 | 选音色：先选表现力较强的音色（例如 `悟空`、`皮六`）<br>参考参数：提取 `spk_emb`，不要传 `ref_text`<br>选择任务：先用一句话测试 `freeform` 与底层多属性 JSON，哪种有效用哪种 |
| 没有现成录音，想先捏出一个满意的新角色声线，再用同一个声音稳定说多句台词。 | 批量捏音：不传参考音频，用 `task="voice_design"` 换 6 到 8 个不同 `seed` 批量生成候选<br>筛选固化：挑出最满意的 5 到 10 秒完整语义候选，按第 3.3 节整理保存<br>稳定续写：后续所有台词改用 `task="seed"` 固定参考这条音频 |
| 克隆某段录音，用这个声音稳定地朗读几百字以上的文章。 | 参考预处理：整理为 5 到 10 秒、44.1 kHz 干声，峰值 -6 至 -3 dBFS，前后预留约 300 毫秒自然静音<br>文本预处理：去掉换行符，按逗号和句号拆成 16 到 38 字的短句<br>参考音频：每一段都固定传入最初的原始参考音频<br>选择任务：`task="seed"`，按字数动态设置 `max_tokens`<br>音频后处理：柔和裁剪边缘静音，铺设连续的背景底噪衔接段落 |
| 克隆某段录音，同时调整某一句的情绪。 | 优先方案：换一段本身带目标情绪的 5 到 10 秒干净录音，用 `task="seed"`<br>备选方案：若没有对应录音，只传 `spk_emb`（不传 `ref_text`），测试 `freeform` 或底层多属性 JSON |
| 用日语或英语参考音，朗读一段或一整篇中文。 | 先生成参考：用外语参考音先生成第一句干净的中文<br>音频预处理：裁掉这第一句开头的轻声杂音<br>选择任务：后续所有中文短句都用 `task="seed"`，固定参考这第一句中文 |
| 精确描述用户的发音习惯（例如让英语中的 `/t/` 爆破音更清晰、突出特定重读或咬字方式）。 | 提示词：用简洁具体的英文或中文描述目标发音习惯（英文正文优先用英文提示词）<br>音频后处理：若清辅音仍偏弱，可在后处理中叠加 5.5 到 8.5 kHz 的轻度瞬态增强 |

---

## 第三部分：分节叙述

下面的代码示例都基于 `Ming-3.0-tts-tiny (7.9B)` 的 8-bit 量化版本。运行前请先加载模型，并为几个常用的预置音色生成中性参考音频，以便在后续反复使用。

```{code-cell}
# 用途：加载 Ming-3.0-tts-tiny (7.9B) 的 8-bit 量化版本，并为常用预置音色准备好后续复用的参考声纹。
# 关注点：这里只加载一次模型与声纹编码器，并把「灵小柔」「悟空」「皮六」的参考保存在 anchors 字典中，供 3.1 与 3.2 节反复使用。
from pathlib import Path
import json
import math
import re
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model
from mlx_audio.tts.models.lingv3_tts.speaker import SPEAKER_SUBPATH, SpeakerEncoder

SR = 44100
OUT_DIR = Path("outputs/ming_3_0_tts_tiny_usage")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "mlx-community/Ming-3.0-tts-tiny-8bit"  # 可替换为本地权重目录
tts = load_model(MODEL_ID)
spk_enc = SpeakerEncoder(Path(tts.config.model_path) / SPEAKER_SUBPATH)

# 为常用预置音色生成一段中性录音并保存参考声纹，供后续示例反复使用
neutral_text = "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"
anchors = {}
for key, voice_name in [("lxr", "灵小柔"), ("wk", "悟空"), ("pl", "皮六")]:
    res = next(tts.generate(
        neutral_text, task="ip", voice=voice_name,
        cfg_scale=2.0, ddpm_steps=15, temperature=0.0, seed=42,
    ))
    wav_path = OUT_DIR / f"anchor_{key}.wav"
    sf.write(wav_path, np.array(res.audio, dtype=np.float32), res.sample_rate)
    anchors[key] = spk_enc(str(wav_path), res.sample_rate)
```

+++

### 3.1 分开控制音色与单句语气

写提示词时，把「谁在说话」和「这一句怎么说」分开，效果会更容易控制：

- 谁在说话（音色）：例如年龄、性别、声音偏低沉还是清亮。适合在设计音色时用一两句话定下来，或者直接用参考音频固定。
- 这一句怎么说（语气）：例如激动、压低声音、放慢语速、带着调侃。适合写在单句指令里，按需要随时改，不要写死在基础音色里。

如果你现在不需要固定某一个特定人的声音，直接不传 `ref_audio` 和 `spk_emb` 就行。去掉声纹约束后，模型对情绪和语气指令的响应通常会比绑定固定音色更明显。

```{code-cell}
# 用途：对比「绑定偏平淡的预置声纹」与「不传声纹」在相同风格指令下的语气起伏差异。
# 关注点：两段调用只差一个 spk_emb 参数，其他文本、指令和采样参数完全相同；试听时重点对比停顿、压低声音和重读的幅度。
text = "推开那扇老旧的木门，屋里静得出奇，只有墙角那座挂钟还在慢悠悠地滴答作响。"
inst_story_zh = "传统评书说书人口吻，抑扬顿挫明显，先放慢压低制造悬念，在转折处加重语气。"

# 对应下方对比表【示例 1A / 基线】：绑定偏平淡的灵小柔声纹再加 freeform（试听：vc-01-dont-bound-lingxiaorou.mp3）
res_dont = next(tts.generate(
    text, task="freeform", spk_emb=anchors["lxr"], instruct=inst_story_zh,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "vc_01_dont_bound.wav", np.array(res_dont.audio, dtype=np.float32), SR)

# 对应下方对比表【示例 1B / 推荐】：不传 spk_emb 与 ref_audio，直接按风格描述生成（试听：vc-01-do-unconstrained-freeform.mp3）
res_do = next(tts.generate(
    text, task="freeform", instruct=inst_story_zh,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "vc_01_do_unconstrained.wav", np.array(res_do.audio, dtype=np.float32), SR)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 听感说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 1A | 绑定 `灵小柔` 声纹再加 `freeform` | 基线（较差） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-01-dont-bound-lingxiaorou.mp3"></audio><br>[vc-01-dont-bound-lingxiaorou.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-01-dont-bound-lingxiaorou.mp3) | 语气被原本的声纹拉回平稳朗读，起伏不大 |
| 示例 1B | 不传声纹，直接加同条 `freeform` | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-01-do-unconstrained-freeform.mp3"></audio><br>[vc-01-do-unconstrained-freeform.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-01-do-unconstrained-freeform.mp3) | 停顿、压低声音和重读的对比明显更强 |

+++

### 3.2 按说话人选择控制方式与提示词语言

如果你必须保留某一个特定说话人的声音，同时又希望改变这一句的情绪，需要注意三件事：

- 去掉 `ref_text`：只传 `spk_emb`（或 `ref_audio`），不要传 `ref_text`，否则模型会沿着原录音的语速和语气继续读。
- 按说话人选对控制方式：`mlx-audio 0.6.11` 的高层 `generate()` 接口把 `emotion`、`basic`、`dialect`、`freeform` 和 `voice_design` 做成了互斥模式。不同说话人对控制方式的反应差别很大：例如 `悟空` 和开源华语男声 `Edmund` 对 `freeform` 反应较好；而 `皮六` 等部分音色用 `freeform` 往往没有明显变化，改用绕过互斥的底层多属性 JSON（同时写明情感、语速、基频和音量）后才明显起作用。每次接入一个新声音前，建议先拿一句话把这两种方式各试一次。
- 可以优先尝试英文提示词：即使要读的正文是中文，用英文写 `freeform` 描述也常常更稳定、语气变化更明显。

```{code-cell}
# 用途：在保留固定声纹（不传 ref_text）的前提下，演示两组对照：
#       1) 同一说话人（悟空）使用中文提示词 vs 英文提示词；
#       2) 同一说话人（皮六）使用 freeform vs 底层多属性 JSON（仅适用于 mlx-audio）。
# 关注点：注意所有调用都不传 ref_text，避免锁定原语速和情绪；同时留意不同说话人对控制方式的反应差异。
inst_story_en = "An expressive Chinese storyteller voice with dramatic pitch rises and falls, pausing for suspense before emphasizing the reveal."

# 对应下方对比表【示例 2A / 基线】：悟空配中文 freeform 提示词（试听：vc-02-compare-wukong-zh-prompt.mp3）
res_wk_zh = next(tts.generate(
    text, task="freeform", spk_emb=anchors["wk"], instruct=inst_story_zh,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
# 对应下方对比表【示例 2B / 推荐】：悟空配英文 freeform 提示词（试听：vc-02-do-wukong-en-prompt.mp3）
res_wk_en = next(tts.generate(
    text, task="freeform", spk_emb=anchors["wk"], instruct=inst_story_en,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "vc_02_wk_zh.wav", np.array(res_wk_zh.audio, dtype=np.float32), SR)
sf.write(OUT_DIR / "vc_02_wk_en.wav", np.array(res_wk_en.audio, dtype=np.float32), SR)

# 对应下方对比表【示例 3A / 基线】：皮六配 freeform（试听：vc-03-dont-piliu-freeform.mp3）
inst_susp = "压低声音、字字克制、语速偏慢，带出悬疑紧迫感。"
res_pl_ff = next(tts.generate(
    text, task="freeform", spk_emb=anchors["pl"], instruct=inst_susp,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "vc_03_pl_freeform.wav", np.array(res_pl_ff.audio, dtype=np.float32), SR)


def generate_multi_attr_json(model, text, spk_emb, assistant_json, cfg_scale=2.1, ddpm_steps=20, temperature=0.3, sigma=0.25, max_tokens=240, seed=42):
    """Bypass high-level single-task mutex in mlx-audio to pass combined attributes."""
    mx.random.seed(int(seed))
    enc = lambda s: model.tokenizer.encode(s, add_special_tokens=False)
    cfg = model.config.tts_config
    ids = enc("<role>HUMAN</role>Please generate speech based on the following description.\n  speaker_1:")
    ids.append(cfg["speaker_start_token_id"])
    spk_pos = len(ids)
    ids += [cfg["audio_patch_token_id"], cfg["speaker_end_token_id"]]
    ids += enc("\n Text input:\n") + enc(text) + enc("<role>ASSISTANT</role>")
    ids += enc(json.dumps(assistant_json, ensure_ascii=False)) + [model.tokenizer.eos_token_id, cfg["audio_start_token_id"]]

    embeds = model.model.model.word_embeddings(mx.array([ids], dtype=mx.int32))
    embeds[0, spk_pos] = model._speaker_embeddings([], spk_emb)[0].astype(embeds.dtype)

    cache = model.model.make_cache()
    history = mx.zeros((1, model.history_size, model.latent_dim), mx.float32)
    latents = []
    minimum = int(cfg.get("minimum_decode_steps", 13))
    threshold = float(cfg.get("stop_threshold", 0.5))
    for _ in range(max_tokens):
        hidden = model.model.model(inputs_embeds=embeds, cache=cache)[:, -1:]
        sampled = model.flowloss.sample(
            hidden, history, cfg=cfg_scale, patch_size=model.patch_size,
            sigma=sigma, temperature=temperature, steps=ddpm_steps,
        )
        latents.append(sampled)
        if len(latents) >= minimum and bool(mx.softmax(model.stop_head(hidden).astype(mx.float32), axis=-1)[0, 0, 1] > threshold):
            break
        embeds = model.linear_proj_audio(sampled.astype(hidden.dtype))
        history = mx.concatenate([history[:, model.patch_size:], sampled], axis=1)
        mx.eval(embeds, history, [s.state for s in cache])

    speech, _, _ = model.audio.decode(
        mx.concatenate(latents, axis=1).astype(model.audio.decoder.fc1.weight.dtype),
        use_cache=False, last_chunk=True,
    )
    mx.eval(speech)
    return np.array(speech[0].astype(mx.float32), dtype=np.float32)


# 对应下方对比表【示例 3B / 推荐】：皮六配底层多属性 JSON（试听：vc-03-do-piliu-json.mp3）
js_suspense = {
    "audio_sequence": [{
        "序号": 1, "说话人": "speaker_1", "方言": None,
        "情感": "恐惧", "风格": "压低声音、字字克制、在逗号处刻意拉长停顿制造悬疑紧迫感",
        "语速": "慢速", "基频": "低", "音量": "低",
        "BGM": {"Genre": None, "Mood": None, "Instrument": None, "Theme": None, "ENV": None, "SNR": None},
        "IP": None,
    }]
}
sf.write(OUT_DIR / "vc_03_pl_json.wav", generate_multi_attr_json(tts, text, anchors["pl"], js_suspense), SR)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 2A | `悟空` 配中文 `freeform` 提示词 | 基线（中文提示词） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-02-compare-wukong-zh-prompt.mp3"></audio><br>[vc-02-compare-wukong-zh-prompt.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-02-compare-wukong-zh-prompt.mp3) | 中文说书指令驱动中文句子 |
| 示例 2B | `悟空` 配英文 `freeform` 提示词 | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-02-do-wukong-en-prompt.mp3"></audio><br>[vc-02-do-wukong-en-prompt.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-02-do-wukong-en-prompt.mp3) | 同义英文指令驱动中文句子，起伏更稳定 |
| 示例 3A | `皮六` 配 `freeform` | 基线（较差） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-03-dont-piliu-freeform.mp3"></audio><br>[vc-03-dont-piliu-freeform.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-03-dont-piliu-freeform.mp3) | 悬疑感偏弱 |
| 示例 3B | `皮六` 配底层多属性 JSON | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-03-do-piliu-json.mp3"></audio><br>[vc-03-do-piliu-json.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-03-do-piliu-json.mp3) | 同时指定情感、语速、基频和音量，压迫感更明确 |

+++

### 3.3 准备与预处理参考音频

很多克隆杂音、吞字、风格漂移和提前截断问题，根源不在提示词，而在传入的参考音频本身。在使用 `Ming-3.0-tts-tiny (7.9B)` 做音色克隆前，建议按以下清单检查和整理参考音频：

- 时长与语义：控制在 5 到 10 秒，包含完整句子，不要在词句中间硬截断。
- 采样率与纯净度：44.1 kHz 及以上，单人干净人声，尽量不含背景音乐、环境噪声或多人混声。
- 音量水平与截幅：没有削波截幅，峰值电平（Peak）归一化到 -6 到 -3 dBFS 左右（例如 -4.5 dBFS），不要使用过轻的录音。
- 静音控制：内部不要留超过 1 秒的长停顿，结尾尤其不要留超过 1 秒的空白（否则容易触发约 1 秒提前截断）；前后保留约 300 毫秒的自然底噪留白即可（优先直接从原录音中多切出 300 毫秒自然静音，若原音频已紧裁则用匹配底噪补齐，不要直接拼入纯数字零）。

```{code-cell}
# 用途：将原始参考音频整理为 44.1 kHz 单声道干声，检查时长与截幅，做 Peak -4.5 dBFS 归一化，并按需补齐前后 300 毫秒自然底噪留白。
# 关注点：不要用全零数组拼接静音；这里按原录音最安静片段的底噪电平生成极低噪声留白，同时避免 0 毫秒紧裁的句首杂音和超过 1 秒尾静音导致的提前截断。
import subprocess

def prepare_ref_audio(
    src_path: str,
    dst_path: str,
    target_sr: int = SR,
    target_peak_dbfs: float = -4.5,
    pad_ms: int = 300,
) -> None:
    tmp = Path(dst_path).with_suffix(".tmp44k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src_path, "-ac", "1", "-ar", str(target_sr), "-c:a", "pcm_f32le", str(tmp)],
        check=True,
    )
    x, sr = sf.read(tmp, dtype="float32")
    tmp.unlink(missing_ok=True)
    if x.ndim > 1:
        x = x.mean(axis=1)

    # 裁剪首尾多余长静音，仅保留有效语音核心
    win = int(sr * 0.01)
    n = (len(x) // win) * win
    db = 20.0 * np.log10(np.sqrt(np.mean(x[:n].reshape(-1, win) ** 2, axis=1) + 1e-12))
    active = np.where(db > -48.0)[0]
    if len(active):
        s0 = max(0, int(active[0] * win) - int(sr * 0.015))
        s1 = min(len(x), int((active[-1] + 1) * win) + int(sr * 0.015))
        x = x[s0:s1].copy()

    # Peak 归一化至 -6 ~ -3 dBFS 区间，避免过轻或削波
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1e-9:
        x = np.clip(x * ((10.0 ** (target_peak_dbfs / 20.0)) / peak), -0.99, 0.99).astype(np.float32)

    # 用极低电平匹配底噪补齐前后 300 毫秒留白（而非纯数字零）
    pad_n = int(sr * pad_ms / 1000.0)
    rng = np.random.default_rng(42)
    quiet_rms = float(np.percentile(np.abs(x), 8)) if len(x) else 1e-4
    noise_level = float(np.clip(quiet_rms * 0.25, 1e-5, 10.0 ** (-52.0 / 20.0)))
    lead = rng.standard_normal(pad_n).astype(np.float32) * noise_level
    tail = rng.standard_normal(pad_n).astype(np.float32) * noise_level
    fn = min(len(x) // 4, int(sr * 0.015))
    if fn > 4:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        x[:fn] *= ramp
        x[-fn:] *= ramp[::-1]

    out = np.concatenate([lead, x, tail]).astype(np.float32)
    sf.write(dst_path, out, sr, subtype="PCM_16")
    dur = len(out) / sr
    print(f"已保存规范参考音频: {dst_path} | sr={sr} Hz | dur={dur:.2f}s (建议 5–10s)")

# 对应下方对比表【示例 4B / 推荐】（试听：ref-01-do-pad-300ms.mp3）、【示例 5B / 推荐】（试听：ref-02-do-44k-dry.mp3）与【示例 6B / 推荐】（试听：ref-03-do-fullspec-44k-lf.mp3）
# prepare_ref_audio("raw_speaker.wav", str(OUT_DIR / "ref_clean_44k.wav"))
```

| 编号 | 对比项目 | 对比定位 | 试听与文件 | 听感说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 4A | 参考末尾留 1.5 秒长静音 | 基线（问题参考） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-01-dont-longtail-1500ms.mp3"></audio><br>[ref-01-dont-longtail-1500ms.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-01-dont-longtail-1500ms.mp3) | 约 1 秒处直接提前中断 |
| 示例 4B | 参考前后预留 300 毫秒静音（44.1 kHz、峰值 -4.5 dBFS） | 推荐（规范参考） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-01-do-pad-300ms.mp3"></audio><br>[ref-01-do-pad-300ms.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-01-do-pad-300ms.mp3) | 完整自然读完，起止干净 |
| 示例 5A | 16 kHz 低采样率且混入轻微背景音的参考 | 基线（问题参考） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-02-dont-16k-bgm.mp3"></audio><br>[ref-02-dont-16k-bgm.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-02-dont-16k-bgm.mp3) | 背景音瑕疵被带入合成语音，高频偏毛糙 |
| 示例 5B | 44.1 kHz 纯净干声规范参考 | 推荐（规范参考） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-02-do-44k-dry.mp3"></audio><br>[ref-02-do-44k-dry.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-02-do-44k-dry.mp3) | 人声干净，细节清晰 |
| 示例 6A | 250 字长文：使用 24 kHz 0 毫秒紧裁参考 | 基线（旧参考） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-03-dont-legacy-24k-lf.mp3"></audio><br>[ref-03-dont-legacy-24k-lf.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-03-dont-legacy-24k-lf.mp3) | 个别句段风格偏离、容易出现吞字或漏读 |
| 示例 6B | 250 字长文：使用 44.1 kHz 规范参考 | 推荐（规范参考） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-03-do-fullspec-44k-lf.mp3"></audio><br>[ref-03-do-fullspec-44k-lf.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-03-do-fullspec-44k-lf.mp3) | 全篇音色与节奏连贯，字句准确度明显更高 |

+++

### 3.4 构造独特而稳定的角色音色

如果现有的预置音色和外部录音都不符合要求，`Ming-3.0-tts-tiny (7.9B)` 在从零捏音色与低杂音方面表现更稳，可以用三种方式来构造并固定一个新角色（完整的声纹混音、`.npy` 保存和 `ffmpeg` 处理代码也可以参阅 [部署指南的第 5 节](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb)）：

- 批量随机捏音、筛选并固定为克隆参考：不传任何参考音频，用 `task="voice_design"` 和一两句简洁描述，更换 6 到 8 个不同的随机种子（`seed`）批量生成一批 5 到 10 秒的完整句干声。听一遍挑出最满意的一条，按第 3.3 节的方法规范整理后保存下来，后续所有台词全部改用 `task="seed"` 固定参考这条音频（也可以提取 192 维 `spk_emb` 存为 `.npy`）。这样既能挑到喜欢的独特声线，又不会在说多句台词时每句换人。
- 混合两位预置音色：提取两位预置音色的 192 维 `spk_emb`，按比例做保持 L2 范数不变的线性插值（例如 0.5 比 0.5），可以不用训练就得到介于两者之间的新音色。
- 先做音频后处理再让模型模仿：对于超出普通人声范围的效果（例如科幻机器人、复古收音机、卡通升调角色），可以先生成一段基础人声，用 `ffmpeg` 加上金属滤波、窄带压缩或升调，再把处理后的音频当作 `ref_audio` 和 `ref_text` 交给 `task="seed"` 去说新台词。这样不用每一句都重复做音频处理。

```{code-cell}
# 用途：演示「批量多 seed 捏音 -> 选出最满意的候选固化 -> task="seed" 稳定续写两句台词」，并与「每句重新跑 voice_design」做对照。
# 关注点：不固定参考时（示例 7A），连续两句容易出现音色和角色偏移；挑好一条 5 到 10 秒的规范候选固化后再克隆（示例 7B），两句能保持同一个说话人。
style_lazy = "年轻女性，声音慵懒松弛，语速偏慢，带一点轻柔的气声和漫不经心的尾音，像午后刚睡醒在跟熟人闲聊。"
anchor_txt = "哎呀，外头太阳这么大，咱们干脆别出门了，在家吹着风喝口冰茶，慢慢挑部老片子看吧。"

# 1. 批量生成 6 个不同 seed 的候选声线，人工试听挑选最满意的一条
for s in [11, 23, 37, 42, 64, 88]:
    cand = next(tts.generate(
        anchor_txt, task="voice_design", style=style_lazy, lang_code="zh",
        cfg_scale=1.9, ddpm_steps=20, temperature=0.40, sigma=0.25, seed=s,
    ))
    sf.write(OUT_DIR / f"lazy_cand_seed{s}.wav", np.array(cand.audio, dtype=np.float32), SR)

# 2. 将挑中的候选按第 3.3 节规范整理并固化为参考音频
crafted_ref = str(OUT_DIR / "lazy_crafted_ref.wav")
prepare_ref_audio(str(OUT_DIR / "lazy_cand_seed11.wav"), crafted_ref)

lines = [
    "哎呀，今天外头晒得实在不想动弹，干脆泡杯冰美式窝在沙发里，慢慢把这部老电影看完算了。",
    "晚饭也别折腾了，冰箱里还剩半盒番茄和几个鸡蛋，随便煮碗面条凑合一顿，吃完早点洗漱睡觉。",
]

# 对应下方对比表【示例 7A / 基线】：两句分别跑 voice_design，不固定参考（试听：craft-01-dont-unanchored-vd.mp3）
for idx, line in enumerate(lines):
    r_un = next(tts.generate(
        line, task="voice_design", style=style_lazy, lang_code="zh",
        cfg_scale=1.9, ddpm_steps=20, temperature=0.35, sigma=0.25, seed=42 + idx * 7,
    ))
    sf.write(OUT_DIR / f"craft_unanchored_{idx}.wav", np.array(r_un.audio, dtype=np.float32), SR)

# 对应下方对比表【示例 7B / 推荐】：固定使用挑选并规范化的参考音频克隆续写（试听：craft-01-do-crafted-clone.mp3）
for idx, line in enumerate(lines):
    r_an = next(tts.generate(
        line, task="seed", ref_audio=crafted_ref, ref_text=anchor_txt, lang_code="zh",
        cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.20, seed=42 + idx,
    ))
    sf.write(OUT_DIR / f"craft_anchored_{idx}.wav", np.array(r_an.audio, dtype=np.float32), SR)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 7A | 每句分别跑 `voice_design`（不固定参考） | 基线（角色易偏移） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/craft-01-dont-unanchored-vd.mp3"></audio><br>[craft-01-dont-unanchored-vd.mp3](../../../resources/assets/model-usage/ming-3.0-speech/craft-01-dont-unanchored-vd.mp3) | 两句之间容易听出说话人不一致 |
| 示例 7B | 先批量捏音挑出候选、规范固化后用 `task="seed"` 续写 | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/craft-01-do-crafted-clone.mp3"></audio><br>[craft-01-do-crafted-clone.mp3](../../../resources/assets/model-usage/ming-3.0-speech/craft-01-do-crafted-clone.mp3) | 两句保持同一个懒洋洋松弛声线，质感稳定 |

+++

### 3.5 停顿、副语言标签与发音习惯

`Ming-3.0-tts-tiny (7.9B)` 的词表里没有专门的停顿符、重音符或 SSML 标签。想要在句子内部控制停顿和发声动作，请只使用以下两类经过验证的写法：

- 标准标点：中文逗号、句号和双省略号 `……` 是最稳定、没有副作用的停顿方式。破折号和单个感叹号的加强效果偏弱。正文中不要放换行符 `\n`。
- 官方 14 个区分大小写的半角方括号标签（无论是在 `paralinguistic`、`ip` 还是 `freeform` 模式下，都可以直接触发，不需要额外参考音频）：
  - `[Breathing]`（换气）、`[Cough]`（咳嗽）、`[Sigh]`（叹气）、`[Laughter]`（笑声）、`[Uhm]`（犹豫）
  - `[Surprise-ah]`、`[Surprise-oh]`（惊讶）
  - `[Dissatisfaction-hnn]`（不满）、`[Confirmation-en]`（肯定）
  - `[Question-ei]`、`[Question-ah]`、`[Question-en]`、`[Question-oh]`、`[Question-huh]`（五类疑问）

如果你想描述特定的发音习惯（例如让英语中的 `/t/` 爆破音更清晰、突出某种连读或咬字方式），可以用简洁具体的文字写在提示词里（英文正文优先用英文描述）；如果清辅音听起来仍然偏弱，可以在音频后处理中叠加 5.5 到 8.5 kHz 的轻度瞬态增强。

同时需要注意：`Ming-3.0-tts-tiny (7.9B)` 目前无法在单次推理中执行精确到单个汉字或符号边界的规则。例如「只重读句子里每一个『我』」或「只在引号里面压低声音并放慢速度」，风格通常会扩散到整句话，或者完全没有变化。如果确实需要精确的停顿，可以把句子在自然停顿处拆成 2 到 3 段后再拼接，但不要拆成 6 段以上的零碎字词，否则很容易听出音色断层。

```{code-cell}
# 用途：对比「自行编写的未登记括号标签」与「官方 14 个标签配合省略号」的朗读差异。
# 关注点：在 task="ip" 模式下无需参考音频；试听时注意示例 8A 如何把括号里的文字直接念出来，而示例 8B 会发出对应的叹气、犹豫和笑声。

# 对应下方对比表【示例 8A / 基线（错误写法）】：自造未登记的括号和中文圆括号（试听：vc-04-dont-invalid-brackets.mp3）
s_bad = "[Pause]今天赶完最后一班地铁，（压低声音）本来以为会淋成落汤鸡，(laughter)没想到雨刚好停了。"
res_bad = next(tts.generate(s_bad, task="ip", voice="悟空", cfg_scale=2.0, ddpm_steps=15, temperature=0.2, seed=42))
sf.write(OUT_DIR / "vc_04_dont_brackets.wav", np.array(res_bad.audio, dtype=np.float32), SR)

# 对应下方对比表【示例 8B / 推荐】：标准标点加上官方 14 个标签（试听：vc-04-do-tags-and-punc.mp3）
s_ok = "[Sigh]今天赶完最后一班地铁……[Uhm]本来以为会淋成落汤鸡，[Laughter]没想到雨刚好停了。"
res_ok = next(tts.generate(s_ok, task="ip", voice="悟空", cfg_scale=2.0, ddpm_steps=15, temperature=0.2, seed=42))
sf.write(OUT_DIR / "vc_04_do_tags.wav", np.array(res_ok.audio, dtype=np.float32), SR)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 8A | 自造 `[Pause]`、`（压低声音）`、`(laughter)` | 基线（错误写法） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-04-dont-invalid-brackets.mp3"></audio><br>[vc-04-dont-invalid-brackets.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-04-dont-invalid-brackets.mp3) | 模型把括号里的字直接念了出来 |
| 示例 8B | 官方标签配合省略号 `……` | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-04-do-tags-and-punc.mp3"></audio><br>[vc-04-do-tags-and-punc.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-04-do-tags-and-punc.mp3) | 正常发出叹气、犹豫和笑声 |

+++

### 3.6 跨语种复刻音色

使用 5 到 10 秒的单语种参考音频合成另一种语言时，不同方向的效果并不对称：

- 中文参考音转英文或日语：表现稳定，发音自然，原说话人的音色也能保留得很好。
- 英文或日语参考音转中文：可以保留音色，语义也能听懂，但普遍会带一定口音（适合允许异国口音或动漫角色感的场景）。如果是用来朗读**多句或长篇中文**，直接用外语参考音逐段续写还容易在每段开头出现奇怪的过渡音，解决方法见下一节的两步中文参考做法。

```{code-cell}
# 用途：对比两种跨语种复刻方向（中文参考转英文 vs 日语参考转中文）。
# 关注点：调用时通过 lang_code 指定目标输出语言，并把 cfg_scale 适当降到 1.8；试听时注意两个方向的口音自然度差异。
ref_zh = "../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"
ref_zh_txt = "大家好，我是杨一恒，Edmund Yeo，我是马来西亚的导演。"

ref_ja = "../../../resources/assets/ming-3.0-tts/cc0-ref-ja-udhr-female.mp3"
ref_ja_txt = "すべての人間は、生まれながらにして自由であり、かつ、尊厳と権利とについて平等である。"

# 对应下方对比表【示例 9A / 推荐】：中文参考（CC0）转英文（试听：vc-05-do-cross-zh2en-edmund.mp3）
res_zh2en = next(tts.generate(
    "The morning ferry leaves right at seven, so grab a warm coat before heading to the pier.",
    task="seed", ref_audio=ref_zh, ref_text=ref_zh_txt, lang_code="en",
    cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.20, seed=42,
))
sf.write(OUT_DIR / "vc_05_zh2en.wav", np.array(res_zh2en.audio, dtype=np.float32), SR)

# 对应下方对比表【示例 9B / 对照】：日语参考（PD）转中文（试听：vc-05-warn-cross-ja2zh-udhr.mp3）
res_ja2zh = next(tts.generate(
    "清晨的渡轮七点准时出发，去码头之前记得多拿一件厚外套。",
    task="seed", ref_audio=ref_ja, ref_text=ref_ja_txt, lang_code="zh",
    cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.20, seed=42,
))
sf.write(OUT_DIR / "vc_05_ja2zh.wav", np.array(res_ja2zh.audio, dtype=np.float32), SR)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 9A | 中文参考（CC0）转英文 | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-05-do-cross-zh2en-edmund.mp3"></audio><br>[vc-05-do-cross-zh2en-edmund.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-05-do-cross-zh2en-edmund.mp3) | 声纹自然保留，英语发音流畅 |
| 示例 9B | 日语参考（PD）转中文 | 对照（带明显口音，视场景选用） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-05-warn-cross-ja2zh-udhr.mp3"></audio><br>[vc-05-warn-cross-ja2zh-udhr.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-05-warn-cross-ja2zh-udhr.mp3) | 保留了轻柔女声的声线，中文带一定日语口音 |

+++

### 3.7 长文本语音合成

在 `mlx-audio 0.6.11` 中，`Ming-3.0-tts-tiny (7.9B)` 没有内置自动长文切分功能，而且默认的 `max_tokens` 单次上限大约只够生成 20 秒音频（约 100 到 120 字）。如果把一篇几百字的文章直接传给 `task="seed"`，要么会在约 20 秒处被截断，要么在调高 `max_tokens` 后于后半段拖出很长的静音或陷入复读。

另外，**不要把上一段生成的音频拼回 `ref_audio` 里再次输入**（无论是拼上整段还是只拼末尾几秒）。前一段音频里哪怕只有很轻微的加速或高频杂音，重新输入后都会被逐段放大，导致前半段稳定、后半段越说越快甚至变声。

更稳妥的做法是：**把文章拆短，每一段都只固定传入最初的那一段原始参考音频。** 结合下面这些细节处理，可以明显减少截断、杂音和拼接痕迹：

- 按逗号和句号拆成 16 到 38 字的短句：不要只按句号切分，否则 50 字以上的长句子容易出现后半段加速和段尾金属音。也不建议把上限放宽到 44 字以上，否则部分轻柔声线的前后音色稳定度容易变差。同时按句尾标点插入不同长度的停顿（逗号约 80 毫秒，句号约 200 毫秒，问号和感叹号约 250 毫秒）。
- 按字数动态计算 `max_tokens`：按较慢语速（每秒 2.2 个字）估算并多留 40 个 token 的余量，避免慢速段落被提前截断。
- 对无参考音频的第一句做质量检查：用 `voice_design` 生成第一句时，如果这一句刚好截断或质量异常，后面所有接着它生成的句子都会在约 1 秒处提前结束。可以最多尝试 3 个随机种子，拒绝截断、语速超出每秒 2.8 到 7.0 字、音量过轻（低于 `-34 dBFS`）或尾部静音超过 3.5 秒的结果。
- 柔和裁剪边缘并铺设连续的背景底噪：如果开头裁剪阈值设得太严（例如 `-45 dBFS` 且只留 40 毫秒），会把 `/s/`、`/h/` 等轻声辅音和自然吸气声切掉；如果在段落之间硬插固定的 `-65 dBFS` 白噪声，会低于真实录音底噪，听起来像「背景声音突然断了一下」。改为开头用 `-55 dBFS` 并保留 100 毫秒余量，从参考录音最安静的 8% 帧里提取频谱生成一条连续的背景底噪铺在整篇文章下面，再把每段的音量温和对齐到中位数附近（调整幅度限制在 `±4 dB` 以内）。
- 在运行时让 `cfg` 按余弦从 2.4 衰减到 1.2（无需修改 `mlx-audio` 源码）：在采样早期使用较高的 `cfg`（2.4）能帮模型拉大语气和停顿的起伏，在采样晚期降低到 1.2 可以明显减少 6 到 10 kHz 的高频金属音。
- 跨语种长文先生成一句中文再作为固定参考：当参考音频是日语或英语时，先用它生成第一句干净的中文并裁掉开头的轻声杂音，再让后面的所有短句都参考这第一句中文。这样可以消除每段开头奇怪的过渡音，也更容易读准中文；代价是全篇与原始外语参考的音色相似度会略有下降。

> [!NOTE]
> 如果你在合成极轻柔的女声时，觉得采用余弦 `cfg`（从 2.4 开始）后语气偏重，可以把 `cfg_start` 从 2.4 调低到 2.0 再试。

下面是一套可直接运行的长文本核心辅助函数：

```{code-cell}
# 用途：提供长文本稳定合成所需的 5 个辅助函数（短句切分、动态 token 估算、柔和裁边、余弦 cfg 衰减、连续背景底噪合成）。
# 关注点：这些函数可直接组合进自己的长文循环中，且无需修改 mlx-audio 源码；下方对比表中的「推荐（效果更好）」列音频即由这套组合生成。
def split_clauses(text: str, min_chars: int = 16, max_chars: int = 38) -> list[str]:
    """Strip newlines, split on sentence endings, and split sentences > max_chars at commas."""
    clean = re.sub(r"\s+", "", text)
    pieces = []
    for sent in [p for p in re.split(r"(?<=[。！？!?；;])", clean) if p]:
        if len(sent) <= max_chars:
            pieces.append(sent)
            continue
        clauses = [p for p in re.split(r"(?<=[，、：,:])", sent) if p]
        buf = ""
        for cl in clauses:
            if not buf or len(buf) + len(cl) <= max_chars:
                buf += cl
            else:
                pieces.append(buf)
                buf = cl
        if buf:
            pieces.append(buf)
    chunks, buf = [], ""
    for part in pieces:
        if not buf or len(buf) + len(part) <= max_chars:
            buf += part
        else:
            chunks.append(buf)
            buf = part
    if buf:
        if chunks and len(buf) < min_chars:
            chunks[-1] += buf
        else:
            chunks.append(buf)
    return chunks


def dynamic_max_tokens(text: str) -> int:
    """Compute per-chunk token budget assuming slow speech down to 2.2 chars/s."""
    n_chars = len(re.sub(r"[\s，。！？、；：,.!?;:]", "", text))
    return max(140, min(320, int(n_chars / 2.2 * 12.5) + 40))


def trim_edges(arr: np.ndarray, sr: int = SR, lead_db: float = -55.0, tail_db: float = -48.0, lead_pad: float = 0.10, tail_pad: float = 0.10, fade_s: float = 0.025) -> np.ndarray:
    """Trim silence gently without clipping soft leading consonants or breaths."""
    win = max(1, int(sr * 0.02))
    n = (len(arr) // win) * win
    if n == 0:
        return arr.copy()
    rms = np.sqrt(np.mean(arr[:n].reshape(-1, win) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    lead_act = np.where(db > lead_db)[0]
    tail_act = np.where(db > tail_db)[0]
    if len(tail_act) == 0:
        return arr[: int(0.1 * sr)].copy()
    s0 = max(0, int((int(lead_act[0] if len(lead_act) else tail_act[0]) * win / sr - lead_pad) * sr))
    s1 = min(len(arr), int(((int(tail_act[-1]) + 1) * win / sr + tail_pad) * sr))
    out = arr[s0:s1].copy()
    fn = min(len(out) // 4, int(fade_s * sr))
    if fn > 4:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        out[:fn] *= ramp
        out[-fn:] *= ramp[::-1]
    return out


def install_cosine_cfg(model, cfg_start: float = 2.4, cfg_end: float = 1.2) -> None:
    """Wrap model.flowloss.sample at runtime with cosine CFG decay (no site-packages edits)."""
    from mlx_audio.tts.models.bailingmm.bailingmm import get_epss_timesteps

    fl = model.flowloss

    def sample_dynamic(hidden, history, *, cfg=2.0, patch_size=1, sigma=0.25, temperature=0.0, steps=16):
        state = mx.random.normal((hidden.shape[0], fl.latent_dim, patch_size), dtype=mx.float32).transpose(0, 2, 1)
        times = get_epss_timesteps(steps, mx.float32)
        times = times - (mx.cos(math.pi / 2 * times) - 1 + times)
        embedder = fl.cfm.model.x_embedder
        dtype = getattr(embedder, "scales", embedder.weight).dtype
        if not mx.issubdtype(dtype, mx.floating):
            dtype = embedder.bias.dtype
        for i in range(steps):
            frac = i / max(1, steps - 1)
            cfg_t = cfg_end + 0.5 * (cfg_start - cfg_end) * (1.0 + math.cos(math.pi * frac))
            current, cond, past = state.astype(dtype), hidden.astype(dtype), history.astype(dtype)
            t_arr = mx.full((current.shape[0],), times[i], dtype=dtype)
            outputs = fl.cfm.model.forward_with_cfg(current, t_arr, cond, cfg_t, past, patch_size)
            pred, uncond = mx.split(outputs, 2, axis=0)
            pred = uncond + cfg_t * (pred - uncond)
            dt = times[i + 1] - times[i]
            state = state + dt * pred.astype(mx.float32)
            if i < steps - 1:
                noise = mx.random.normal(state.shape, dtype=mx.float32)
                state = state + sigma * math.sqrt(temperature) * mx.sqrt(mx.abs(dt)) * noise
        return state

    fl.sample = sample_dynamic


def synthesize_matched_roomtone(source_audio: np.ndarray, total_samples: int, sr: int = SR) -> np.ndarray:
    """Build a continuous spectral-matched room-tone bed from the quietest 8% frames."""
    rng = np.random.default_rng(1234)
    n_fft, hop = 2048, 512
    win = np.hanning(n_fft).astype(np.float32)
    frames = [source_audio[s : s + n_fft] for s in range(0, len(source_audio) - n_fft, hop)]
    valid = [(float(np.sqrt(np.mean(f * f) + 1e-12)), f) for f in frames]
    valid = [(e, f) for e, f in valid if e > 1e-5]
    if not valid:
        return rng.standard_normal(total_samples).astype(np.float32) * (10.0 ** (-62.0 / 20.0))
    valid.sort(key=lambda x: x[0])
    quiet = valid[: max(3, int(len(valid) * 0.08))]
    mag = np.mean([np.abs(np.fft.rfft(f * win)) for _, f in quiet], axis=0)
    target_db = float(np.clip(20.0 * math.log10(float(np.median([e for e, _ in quiet]))), -66.0, -49.0))
    tile_n = sr * 2
    tile = np.zeros(tile_n + n_fft, dtype=np.float32)
    norm = np.zeros(tile_n + n_fft, dtype=np.float32)
    for s in range(0, tile_n, hop):
        seg = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * math.pi, len(mag))), n=n_fft).astype(np.float32) * win
        tile[s : s + n_fft] += seg
        norm[s : s + n_fft] += win * win
    core = tile[n_fft // 2 : n_fft // 2 + tile_n] / np.maximum(norm[n_fft // 2 : n_fft // 2 + tile_n], 1e-6)
    core *= (10.0 ** (target_db / 20.0)) / max(float(np.sqrt(np.mean(core * core) + 1e-12)), 1e-9)
    return np.tile(core, int(math.ceil(total_samples / tile_n)) + 1)[:total_samples].astype(np.float32)
```

长文本合成对比试听（均使用原创短文与 CC0 / Public Domain 参考音频）：

| 对比项目 | 基线（未优化或较差做法） | 推荐（效果更好） | 听感变化 |
| :--- | :--- | :--- | :--- |
| 一次性输入全文 vs 拆短句固定参考 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/lf-01-dont-tiny-full-direct.mp3"></audio><br>[lf-01-dont-tiny-full-direct.mp3](../../../resources/assets/model-usage/ming-3.0-speech/lf-01-dont-tiny-full-direct.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/lf-03-do-tiny-short-refonly.mp3"></audio><br>[lf-03-do-tiny-short-refonly.mp3](../../../resources/assets/model-usage/ming-3.0-speech/lf-03-do-tiny-short-refonly.mp3) | 一次性输入在 20 秒处被截断；拆短句并固定原始参考后完整读完（约 77.5 秒） |
| 把上一段末尾拼回参考音频 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/lf-02-dont-tiny-cascade-prevtail.mp3"></audio><br>[lf-02-dont-tiny-cascade-prevtail.mp3](../../../resources/assets/model-usage/ming-3.0-speech/lf-02-dont-tiny-cascade-prevtail.mp3) | 见上一行推荐做法 | 3 段长句各在 20 秒处截断，且把上一段拼回参考容易引发加速与音色漂移 |
| 纯文本分段不固定参考 vs 先固定第一句 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/lf-05-dont-tiny-textdesign-unanchored.mp3"></audio><br>[lf-05-dont-tiny-textdesign-unanchored.mp3](../../../resources/assets/model-usage/ming-3.0-speech/lf-05-dont-tiny-textdesign-unanchored.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/lf-05-do-tiny-textdesign-twostep.mp3"></audio><br>[lf-05-do-tiny-textdesign-twostep.mp3](../../../resources/assets/model-usage/ming-3.0-speech/lf-05-do-tiny-textdesign-twostep.mp3) | 不固定参考时每段换人；固定第一句后全篇保持同一沉稳男声（约 73.4 秒） |
| 第一句不做检查 vs 质量检查重试 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-base-suspense-fail.mp3"></audio><br>[hc-lf-base-suspense-fail.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-base-suspense-fail.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-suspense.mp3"></audio><br>[hc-lf-v4-suspense.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-suspense.mp3) | 不检查时第一句截断导致整篇只剩约 15.7 秒；检查重试后完整输出（约 70.5 秒） |
| 固定 `-65 dBFS` 白噪声 vs 连续背景底噪与余弦 `cfg` | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v1-science.mp3"></audio><br>[hc-lf-v1-science.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v1-science.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-science.mp3"></audio><br>[hc-lf-v4-science.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-science.mp3) | 消除句首生硬剪切感和底噪间断，字句读得更准确 |
| 日语参考直接分段 vs 先生成一句中文固定参考 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v1-cross-ja.mp3"></audio><br>[hc-lf-v1-cross-ja.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v1-cross-ja.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-cross-ja.mp3"></audio><br>[hc-lf-v4-cross-ja.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-cross-ja.mp3) | 消除每段开头奇怪的过渡音，中文发音更准确，与原日语参考的相似度略有下降 |

+++

### 3.8 内置预置音色一览

`Ming-3.0-tts-tiny (7.9B)` 内置了中英文预置音色（使用方式：传入 `task="ip"` 与 `voice="<名称>"`，不传参考音频，调用名称需原样传入，不要翻译或修改）。官方推荐优先从 `灵小柔`、`灵楷`、`US_Emma`、`UK_George` 这 4 个音色开始尝试；完整说明可参阅上游 [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)。

#### 英文音色

| 性别 | 风格分类 | 口音 | 调用名称 | 常见场景 |
| :--- | :--- | :--- | :--- | :--- |
| 女声 | 通用 / 助手 | 美式 | `US_Emma` | 语音助手、旁白、产品对话 |
| 女声 | 旁白 / 讲述 | 英式 | `UK_Charlotte` | 有声书、慢节奏旁白 |
| 男声 | 播报 / 讲解 | 英式 | `UK_George` | 有声书、正式播报 |
| 男声 | 通用 / 助手 | 美式 | `US_James` | 日常对话、英文朗读（`mlx-audio` 示例与默认） |

注：前 3 个来自官方音色目录；`US_James` 在 `mlx-audio` 的示例与实际调用中可用。

#### 常规中文音色（33 个）

**女声（22 个）**

| 风格分类 | 调用名称 | 音色特点 | 常见场景 |
| :--- | :--- | :--- | :--- |
| 通用 / 助手 | `灵小柔` | 音色清晰，发音标准，语调平和 | 语音助手、客服、日常播报 |
| 通用 / 助手 | `灵小萌` | 音色偏亮，语速干练 | 有声读物、电台、常规朗读 |
| 通用 / 助手 | `灵韵` | 音色偏亮，语速干练 | 客服播报、问答交互 |
| 通用 / 助手 | `灵小雅` | 音色清晰偏亮，语调明快 | 资讯播报、有声书 |
| 日常对话 | `灵小安` | 音色偏亮，语气轻快 | 语音助手、交互引导 |
| 日常对话 | `灵语汐` | 音色偏亮，语调活泼 | 娱乐内容、日常对话 |
| 日常对话 | `花小呗` | 音高偏高，语调轻快 | 轻松互动、儿童内容 |
| 日常对话 | `灵小月` | 音色偏亮，语调轻快自然 | 生活视频、导览、日常闲聊 |
| 日常对话 | `灵小汐` | 音色清晰，语气自然松弛 | 日常对话、轻松互动 |
| 日常对话 | `灵梦` | 音高偏高，语调柔和上扬 | 角色对话、有声小说、语音提醒 |
| 日常对话 | `灵恬` | 音色柔和偏亮，语气舒缓 | 剧情对话、日常互动 |
| 旁白 / 讲述 | `灵朵儿` | 音色温和，语调平稳从容 | 文化纪录片、散文朗读、电台 |
| 旁白 / 讲述 | `灵婉` | 音色清晰柔和，节奏较慢 | 有声书旁白、夜间电台 |
| 旁白 / 讲述 | `灵小棠` | 音色柔和，语速舒缓 | 旅行视频旁白、电台讲述 |
| 旁白 / 讲述 | `灵小梨` | 音色偏亮，兼顾叙述感与轻快度 | 有声书、电台、自然对话 |
| 旁白 / 讲述 | `灵小芸` | 音色柔和，语气平和细腻 | 播客、访谈、生活视频旁白 |
| 旁白 / 讲述 | `悲伤女声` | 音色偏低柔，语调克制舒缓 | 独白、文艺解说、情感朗读 |
| 播报 / 推广 | `灵小甄` | 音色偏亮，语速轻快 | 商品介绍、短视频解说 |
| 播报 / 推广 | `灵小知` | 音色明亮有力，语气干脆 | 广告配音、宣传片、活动广播 |
| 播报 / 推广 | `灵小惠` | 语速较快，节奏紧凑 | 直播讲解、短视频推广 |
| 播报 / 推广 | `灵小晴` | 语速较快，吐字清晰，音量饱满 | 促销播报、广告配音 |
| 角色配音 | `妩媚妲己` | 音色偏亮，语调轻盈上扬 | 有声书角色、娱乐配音 |

**男声（11 个）**

| 风格分类 | 调用名称 | 音色特点 | 常见场景 |
| :--- | :--- | :--- | :--- |
| 旁白 / 讲述 | `灵楷` | 音色偏低沉，节奏舒缓平稳 | 纪录片旁白、城市视频、散文朗读 |
| 旁白 / 讲述 | `灵小川` | 音色醇厚，语调舒缓细腻 | 纪录片解说、电台、产品评测 |
| 旁白 / 讲述 | `灵小锋` | 音色沉稳，语气自然笃定 | 日常对话、剧集旁白、解说 |
| 旁白 / 讲述 | `灵江` | 音色温和沉稳，语速偏慢 | 回忆录、电台、宣传片旁白 |
| 旁白 / 讲述 | `灵旭` | 音色清晰干净，语调平缓 | 有声书、电台、个人视频旁白 |
| 播报 / 推广 | `灵小琪` | 音色明亮，语调轻快 | 探店视频、内容推荐、生活视频 |
| 角色配音 | `灵空` | 音色低沉，带轻声气音，节奏慢 | 低声独白、夜间播报、剧情对话 |
| 角色配音 | `灵宇` | 音色偏中低，语气轻松自然 | 广播剧、有声小说、角色互动 |
| 角色配音 | `灵朗` | 音色低沉，语速沉稳 | 角色配音、语音留言、广播剧 |
| 角色配音 | `悟空` | 语气起伏明显，节奏变化丰富 | 故事讲述、动画旁白、有声小说 |
| 角色配音 | `皮六` | 音色明亮干脆，节奏张力强 | 广告旁白、反转解说、预告片 |

<details>
<summary>展开查看全部 49 组带情感后缀的中文音色（共 197 个调用名称，按性别与风格分类）</summary>

调用时请按 `<基础音色>_<情感>` 拼接传入（例如 `灵惜梦_高兴`、`灵阅川_悲伤`），不要翻译或改动名称。

**女声（27 组）**

| 风格分类 | 基础音色 | 音色特点 | 可用情感后缀 |
| :--- | :--- | :--- | :--- |
| 播报 / 讲解 | `灵叙柔` | 吐字清晰，语调端庄平稳 | 高兴、惊讶 |
| 播报 / 讲解 | `灵语冰` | 咬字精准，语气客观清晰 | 高兴、悲伤、惊讶 |
| 播报 / 讲解 | `灵心恬` | 音色利落，语调冷静客观 | 中性、高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 播报 / 讲解 | `灵若虚` | 音色清晰，语调平稳客观 | 中性、高兴、悲伤、生气、惊讶、厌恶 |
| 播报 / 讲解 | `灵采薇` | 音色温和，吐字清晰平稳 | 高兴、生气、厌恶 |
| 播报 / 讲解 | `灵绮木` | 语气温和笃定，适合科普讲解 | 高兴、生气、厌恶 |
| 播报 / 讲解 | `灵惜蕊` | 音色清晰，发音标准，语调耐心 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵风信` | 音色偏亮柔和，语调平缓 | 中性、高兴、悲伤、生气、厌恶 |
| 旁白 / 讲述 | `灵语恬` | 音色清晰温和，语气平稳 | 中性、高兴、悲伤、生气、惊讶、恐惧 |
| 旁白 / 讲述 | `灵语萱` | 音色柔和清晰，语调舒缓 | 高兴、悲伤、生气、恐惧、厌恶 |
| 旁白 / 讲述 | `灵妩月` | 音色温和沉稳，语气平和 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵汐月` | 音色柔和，语速偏慢 | 高兴、悲伤 |
| 旁白 / 讲述 | `灵黛嗔` | 音色温和，语气平实肯定 | 高兴、厌恶 |
| 旁白 / 讲述 | `灵熙婉` | 音色偏亮，语调轻快自然 | 高兴、悲伤、恐惧 |
| 日常对话 | `灵悦澜` | 音色偏亮，语气轻松活泼 | 中性、高兴、悲伤、生气、恐惧、厌恶 |
| 日常对话 | `灵未央` | 音色偏亮，语调偏上扬 | 中性、高兴、悲伤、生气、惊讶、恐惧 |
| 日常对话 | `灵雨汐` | 音色柔和，语速偏轻缓 | 中性、高兴、悲伤、惊讶、恐惧 |
| 日常对话 | `灵素心` | 音色偏亮，语调轻快 | 悲伤、厌恶 |
| 日常对话 | `灵语烟` | 音色明亮，语速轻快 | 高兴、悲伤、生气、恐惧、厌恶 |
| 日常对话 | `灵梦瑶` | 音高偏高，吐字清晰柔和 | 中性、高兴、悲伤、生气、惊讶 |
| 职场 / 沟通 | `灵惜梦` | 音色清晰，语气干脆自然 | 中性、高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 职场 / 沟通 | `灵御心` | 音色明亮，语调直接利落 | 中性、高兴、生气 |
| 职场 / 沟通 | `灵悦兮` | 音色明亮，语速轻快 | 中性、高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 职场 / 沟通 | `灵慈萱` | 音色清晰，语气自然直接 | 悲伤、生气、恐惧 |
| 职场 / 沟通 | `灵律雅` | 语调克制平稳，偏日常口语 | 高兴、生气、恐惧 |
| 角色配音 | `灵妙音` | 音色偏低沉，语气果断 | 高兴、悲伤、惊讶、恐惧、厌恶 |
| 角色配音 | `灵心澜` | 音色沉稳，语速偏慢，语气笃定 | 高兴、悲伤 |

**男声（22 组）**

| 风格分类 | 基础音色 | 音色特点 | 可用情感后缀 |
| :--- | :--- | :--- | :--- |
| 播报 / 讲解 | `灵阅川` | 音色浑厚低沉，语调庄重平稳 | 高兴、悲伤、生气、恐惧、厌恶 |
| 播报 / 讲解 | `灵卓然` | 音色醇厚，发音标准，语调客观 | 悲伤、恐惧 |
| 播报 / 讲解 | `灵犀言` | 音色低沉浑厚，吐字稳重 | 悲伤、生气 |
| 播报 / 讲解 | `灵决冥` | 咬字精准，语调冷静平直 | 生气、恐惧、厌恶 |
| 播报 / 讲解 | `灵嘉肴` | 音色明亮，发音标准，语调理性 | 中性、恐惧 |
| 播报 / 讲解 | `灵浅忧` | 音色偏亮，咬字清晰客观 | 高兴、悲伤、恐惧、厌恶 |
| 播报 / 讲解 | `灵妙声` | 发音标准，音色偏清亮（官方目录归为男声） | 中性、悲伤 |
| 旁白 / 讲述 | `灵亦尘` | 音色温和，偏日常自然口语 | 中性、恐惧 |
| 旁白 / 讲述 | `灵言澈` | 音色温和，叙述平稳 | 中性、高兴 |
| 旁白 / 讲述 | `灵孤影` | 音色沉稳，语调平实 | 中性 |
| 旁白 / 讲述 | `灵信远` | 音色清晰温和，语气轻松 | 高兴、悲伤、生气、惊讶、恐惧 |
| 旁白 / 讲述 | `灵思齐` | 音色偏亮，语气亲切平稳 | 高兴、悲伤、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵旭扬` | 音色温和，语调偏柔 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵昭野` | 音色偏亮，语气轻松 | 高兴、悲伤、厌恶 |
| 日常对话 | `灵逸风` | 音色清爽，语调随意松弛 | 中性、高兴、悲伤、惊讶、恐惧 |
| 日常对话 | `灵渊霆` | 语气自然松弛，偏日常口语 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 日常对话 | `灵断尘` | 语调轻快，表达干脆 | 高兴、悲伤、惊讶、恐惧、厌恶 |
| 日常对话 | `灵寒陌` | 音色偏亮，语速偏快 | 高兴、厌恶 |
| 职场 / 沟通 | `灵惊鸿` | 语气干脆随和，偏沟通场景 | 高兴、悲伤、生气、惊讶、厌恶 |
| 角色配音 | `灵晓声` | 音色偏低沉，语气从容笃定 | 中性、高兴、悲伤、惊讶、厌恶 |
| 角色配音 | `灵语尘` | 音色低沉略沙哑，适合独白与悬疑 | 中性、高兴、悲伤、惊讶、恐惧、厌恶 |
| 角色配音 | `灵惊涛` | 带南宁地域口音，偏日常口语 | 恐惧 |

</details>

<details>
<summary>展开查看 8 个影视与动画角色音色名称（官方未标注性别与风格）</summary>

以下名称摘自官方目录，官方未标注性别与风格描述；公开或商业使用时请注意对应作品的版权与合规要求：

`蜡笔小新_野原美伢 (美伢)`、`小猪佩奇_佩奇`、`康熙王朝_康熙`、`西游记_唐僧`、`甄嬛传_四郎`、`水浒传_武松`、`水浒传_潘金莲`、`雍正王朝_雍正`

</details>
---

## 第四部分：FAQ（按现象查询如何控制）

| 听到的现象 | 可能的原因 | 建议的调整方法 |
| :--- | :--- | :--- |
| 写了很详细的风格指令，但声音几乎没有起伏 | 绑定了偏平淡或控制方式不匹配的声纹（例如 `灵小柔` 或 `皮六` 走了 `freeform`），或者同时传入了 `ref_text` | 不需要固定音色时省略 `spk_emb`；需要固定音色时删掉 `ref_text`，换用表现力更强的音色，或者改用第 3.2 节的底层多属性 JSON |
| 括号里的说明被模型直接念出来了 | 使用了未登记的标签（例如 `[Pause]`、`[停顿]`、`(laughter)`、`（压低声音）`） | 只使用第 3.5 节列出的 14 个官方半角方括号标签，并注意大小写 |
| 音频在 1 秒多就突然中断 | 正文中包含换行符 `\n`，或者参考音频末尾留有超过 1 秒的过长静音 | 把正文中的换行符替换成逗号或句号；不要在参考音频末尾留超过 1 秒的空白，按第 3.3 节保留约 300 毫秒自然静音即可 |
| 克隆出来的声音开头带轻微杂音，或整体偏毛糙发虚 | 参考音频 0 毫秒紧裁、音量过轻或截幅，或者混入了背景音乐与低采样率失真 | 按第 3.3 节把参考整理为 44.1 kHz 干净干声、峰值 -6 至 -3 dBFS，并保留前后约 300 毫秒自然底噪留白 |
| 音频末尾拖出 10 秒以上的空白静音 | 低音量、慢语速的多属性 JSON 让停止判断延迟触发 | 在后处理中用 `trim_edges()` 裁掉尾部静音并加上 20 毫秒淡出 |
| 长段末尾出现明显的金属音或电音 | 单段长度超过约 100 字，或者 `cfg_scale` 与 `temperature` 设得过高 | 把单段长度拆到 16 到 38 字，降低 `cfg_scale` 到 1.6 至 1.8，或使用第 3.7 节的 `install_cosine_cfg(tts, 2.4, 1.2)` |
| 拼接处听起来像硬剪切，句子开头有点被切断，或者背景声音一顿一顿的 | 开头裁剪阈值太严（`-45 dBFS`）切掉了轻声辅音和吸气，或者间隔里插入的固定白噪声低于真实录音底噪 | 开头改用 `-55 dBFS` 并留出 100 毫秒余量，改用 `synthesize_matched_roomtone()` 铺设连续背景底噪 |
| 长文章越往后说越快，甚至后半段变声 | 把上一段生成的音频拼回了 `ref_audio` 里再次输入 | 不要把上一段拼回参考音频，每一段都只固定传入最初的那一段原始参考音频 |
| 纯文本长文每换一段就像换了一个人 | 每段只传文字风格描述，没有固定音频参考 | 先用 `voice_design` 生成第一句并做质量检查，后面的短句全部改用 `task="seed"` 参考这第一句 |
| 第一句正常，但后面所有句子都在约 1 秒处中断 | 第一句 `voice_design` 音频触及 `max_tokens` 截断或质量异常，导致后面的句子立刻触发停止判断 | 给第一句加上质量检查（最多尝试 3 个随机种子），并使用 `dynamic_max_tokens()` |
| 日语或英语参考音读中文长文时，每段开头都有奇怪的过渡音 | 外语参考音频末尾到中文正文的过渡在每一段都被重复触发 | 先用外语参考音生成第一句干净的中文（裁掉开头轻声杂音），后续所有段落都参考这第一句中文 |

---

## 参考音频许可与相关文档

- `cc0-ref-zh-edmund.mp3`：CC0 1.0，来源 [File:Edmund Yeo - voice - ch 150127 1828.wav](https://commons.wikimedia.org/wiki/File:Edmund_Yeo_-_voice_-_ch_150127_1828.wav)
- `cc0-ref-ja-udhr-female.mp3`：Public Domain，来源 [File:Universal Declaration of Human Rights-jpn-Art1.ogg](https://commons.wikimedia.org/wiki/File:Universal_Declaration_of_Human_Rights-jpn-Art1.ogg)
- 本地部署指南：[Ming-3.0-tts-tiny (7.9B) 与 Ming-3.0-tts-0.5B 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb)
- 同系列其他模型指南：[Ming-3.0-tts-0.5B 使用与提示词指南](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb) · [Ming-3.0-audio-tiny (9.3B) 使用与提示词指南](../ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb)
