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

# Ming-3.0-audio-tiny (9.3B) 使用与提示词指南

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

> [!TIP]
> 本指南记录的是一些常见的使用技巧与经验，并非适用于所有场景的唯一最佳实践。如果计划在正式工作中使用，可以在 [ant-ling.com](https://www.ant-ling.com/) 或 [maas.antdigital.com/models](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测，验证不同方案的效果。

本指南面向已经部署好 `Ming-3.0-audio-tiny (9.3B)` 的开发者，整理了它在语音对话、语音合成、长文本朗读与语音识别方面的实用技巧和边界。如果你还没有完成环境安装，请先阅读 [Ming-3.0-audio-tiny (9.3B) 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny-zh.ipynb)。

---

## 第一部分：问题和背景

和纯文本大语言模型相比，端到端音频模型的接口和输出行为没有那么标准。`Ming-3.0-audio-tiny (9.3B)` 是一个总参数量约 9.3B、每次推理激活约 2.7B 参数的混合专家音频语言模型，内部由负责理解与文本生成的 Thinker 和负责把文本变成声音的内置 Talker 两部分组成（只有在请求 `spoken_dialogue` 或 `tts` 任务时才会加载 Talker）。

因为存在两个阶段，不同参数的生效范围并不一样，换一种提示词语言或换一个说话人也可能导致输出差异很大。为了在具体任务上拿到好效果，通常需要针对性地多试几次。

本指南基于以下模型与框架编写：

- 模型：`Ming-3.0-audio-tiny (9.3B)` 的 8-bit 量化版本
- 框架：`mlx-audio 0.6.11`

---

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 用语音对话模式引导回复语气 | 在 `spoken_dialogue` 模式下使用中文 `system_prompt`，并明确列出允许使用的 14 个官方标签 | 在 `spoken_dialogue` 模式下写没有标签限制的英文 `system_prompt` | 如果不限制标签范围，Thinker（尤其是英文提示词下）容易自己编造 `[The host sighs]` 之类的舞台指示，随后被 Talker 直接念出来 |
| 直接调用内置 Talker 控制语气 | 不需要锁定特定声纹时，显式传入 `use_zero_spk_emb=True`，并优先使用英文提示词或英文 JSON 模板 | 绑定 `灵小柔` 或 `皮六` 等固定声纹去跑强情绪多属性 JSON，或使用中文高基频 JSON 模板 | 绑定固定声纹直接调用 Talker 时，强情绪指令往往很难起作用；如果使用中文高基频 JSON 模板，还容易把声音推高发尖 |
| 克隆音色并朗读长文章 | 保持默认的 `raw_text=False`，直接传入整篇中文长文与原始 `ref_audio`、`ref_text` | 把上一段生成的音频拼回 `ref_audio` 里再次输入 | 默认模式会自动按约 24 字短句切分并固定使用原始参考。如果把上一段音频拼回参考，后半段容易越说越快、出现音色漂移 |
| 没有参考音频，用文字描述朗读长文章 | 先切分成短句再调用，或者换用 `Ming-3.0-tts-tiny (7.9B)` 先生成第一句固定参考 | 直接把风格指令和整篇几百字长文一起传给 `Ming-3.0-audio-tiny (9.3B)` | 带风格指令时会跳过约 24 字的自动切分。如果直接传入长文，后半段容易陷入乱码或长时间复读 |
| 停顿与局部发声 | 使用标准标点（逗号、句号、省略号）和 14 个区分大小写的官方半角方括号标签 | 自己编写 `[Pause]`、`(laughter)`、`（压低声音）` 等未登记标签 | 词表里没有未登记的标签。如果自行编写，模型会把括号里的文字直接念出或忽略 |
| 语音识别中提高专有名词准确度 | 在 `asr` 模式的 `text` 参数里拼接 `Hotwords: ...` 来提供词汇表 | 尝试传递 `hotwords=[...]` 数组参数 | `Ming-3.0-audio-tiny (9.3B)` 在 `mlx-audio` 中没有独立的 `hotwords` 数组参数。如果直接传数组参数会报错 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 实现一问一答的语音对话，并让回复带上自然的停顿和笑声。 | 选择任务：`task="spoken_dialogue"`<br>提示词：使用中文 `system_prompt`，明确列出允许使用的 14 个官方标签白名单<br>选音色：优先选用 `悟空` 等表现力较强的音色 |
| 不绑定特定声纹，直接用内置 Talker 做自由风格合成。 | 参数设置：开启 `use_zero_spk_emb=True`<br>提示词：优先使用英文风格提示词或英文 JSON 模板 |
| 克隆参考音频，稳定朗读一篇中文长文章。 | 参考音频：提供最初的 `ref_audio` 与 `ref_text`<br>参数设置：保持默认 `raw_text=False`，直接传入全文<br>交付检查：抽听检查是否有个别句段换气声偏重 |
| 跨语种复刻音色。 | 优先方向：中文参考音转英文或日语（英文或日语参考音转中文通常会带较明显口音） |
| 开启思考模式做逻辑或数值推理。 | 参数设置：开启 `thinking=True`，保持默认贪婪解码 `temperature=0.0` |

---

## 第三部分：分节叙述

### 3.1 语音对话中的停顿与副语言标签

`Ming-3.0-audio-tiny (9.3B)` 可以让 Thinker 根据你的指令，在生成回复文本时主动加入停顿标点和副语言标签，再直接交给 Talker 念出来。配合中文 `system_prompt` 和 `悟空` 等表现力较强的音色，回复的语气起伏会非常自然。

关键在于：**必须在中文 `system_prompt` 里明确写出允许使用的 14 个官方标签白名单**，不要让模型自己编造新的标签。

官方 14 个有效标签（半角方括号，区分大小写）：`[Breathing]`、`[Cough]`、`[Sigh]`、`[Laughter]`、`[Uhm]`、`[Surprise-ah]`、`[Surprise-oh]`、`[Dissatisfaction-hnn]`、`[Confirmation-en]`、`[Question-ei]`、`[Question-ah]`、`[Question-en]`、`[Question-oh]`、`[Question-huh]`。

```{code-cell}
# 用途：演示在 spoken_dialogue 模式下，通过中文 system_prompt 限制官方 14 个标签白名单，让模型生成带自然停顿和笑声的语音回复。
# 关注点：重点看 system_prompt 中对标签白名单的约束；运行后会保存 dialogue_reply.wav 并打印 res.text，可直接检查模型是否自造了未登记标签。
from mlx_audio import sts
import numpy as np
import soundfile as sf

model = sts.load("mlx-community/Ming-3.0-audio-tiny-8bit")

system_prompt = (
    "你是一位轻松幽默的科普讲解员，请用自然口语回答问题。"
    "可以在合适的位置使用逗号、句号和省略号，并且只能从下面这 14 个标签中挑选使用（不要自造任何其他括号或标签）："
    "[Breathing]、[Cough]、[Sigh]、[Laughter]、[Uhm]、[Surprise-ah]、[Surprise-oh]、"
    "[Dissatisfaction-hnn]、[Confirmation-en]、[Question-ei]、[Question-ah]、[Question-en]、[Question-oh]、[Question-huh]。"
)

res = next(model.generate(
    task="spoken_dialogue",
    audio="question.wav",  # 替换为你的提问音频路径
    system_prompt=system_prompt,
    voice="悟空",
))
sf.write("dialogue_reply.wav", np.array(res.audio, dtype=np.float32), res.sample_rate)
print("回复文本:", res.text)
```

+++

### 3.2 直接调用内置 Talker 提高语气起伏

在 `mlx-audio 0.6.11` 中，`Ming-3.0-audio-tiny (9.3B)` 内置的 Talker 支持 `use_zero_spk_emb=True`。

当你不需要锁定某一个特定人的声音时，开启 `use_zero_spk_emb=True` 并优先使用英文提示词，语气起伏通常会比中文提示词更明显。如果使用多属性 JSON 控制，也建议优先使用英文模板，避免中文高基频模板把声音推高发尖。

+++

### 3.3 绑定固定声纹时的边界

如果在 `Ming-3.0-audio-tiny (9.3B)` 上绑定了固定声纹（例如 `灵小柔`、`皮六` 或能量很高、语速很快的录音），再直接调用 Talker 施加强烈或相反方向的情绪指令，往往很难起作用。

如果你需要「保留固定声纹的同时做细腻的情绪调节」，建议改用 [Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb)。

+++

### 3.4 长文本语音合成

`Ming-3.0-audio-tiny (9.3B)` 在长文本克隆上的表现取决于有没有触发底层的自动切分：

- 克隆中文长文（提供 `ref_audio` 与 `ref_text`，保持默认 `raw_text=False`）：底层会自动按约 24 字短句切分，并且每一段都固定使用最初的原始参考音频，整体比较稳定。需要注意的是，个别句段偶尔会出现偏重的换气声，关键交付前建议抽听检查。
- 不要把上一段生成的音频拼回 `ref_audio`：否则同样容易出现前半段稳定、后半段加速和音色漂移。
- 纯文本风格描述加长文不要直接传入：当检测到风格指令时，底层会跳过自动切分，在长文下容易陷入乱码复读。这类场景请改用 `Ming-3.0-tts-tiny (7.9B)` 先生成第一句固定参考的做法。

+++

### 3.5 跨语种复刻音色与专有名词识别

- 跨语种复刻音色：和同系列其他模型一样，中文参考音转英文或日语表现稳定；英文或日语参考音转中文虽然能保留音色，但通常会带有比较明显的口音（适合允许异国口音的场景）。
- 语音识别词汇表：在 `task="asr"` 中，如果想提高专有名词或人名的识别准确度，可以在 `text` 参数末尾拼接 `Hotwords: 词1, 词2, 词3`。

+++

### 3.6 内置预置音色一览

在 `spoken_dialogue` 或 `tts` 模式下，如果不提供 `ref_audio` 和 `spk_emb`，可以通过 `voice` 参数指定预置音色（在 `mlx-audio` 中默认使用 `US_James`）。`Ming-3.0-audio-tiny (9.3B)` 内置的 Talker 沿用与 `Ming-3.0-tts-0.5B` 相同的预置音色目录；下表先列出部分常用音色，其余目录音色可按相同名称传入。

#### 常用音色

| 性别 | 风格分类 | 语种 / 口音 | 调用名称 | 常见场景 |
| :--- | :--- | :--- | :--- | :--- |
| 女声 | 通用 / 助手 | 中文 | `灵小柔` | 语音助手、客服、日常对话 |
| 男声 | 旁白 / 讲述 | 中文 | `灵楷` | 纪录片旁白、电台、有声书 |
| 男声 | 角色配音 | 中文 | `悟空` | 语气起伏较大的对话、故事讲述 |
| 男声 | 角色配音 | 中文 | `皮六` | 广告旁白、解说 |
| 女声 | 通用 / 助手 | 英文（美式） | `US_Emma` | 语音助手、旁白、产品对话 |
| 男声 | 播报 / 讲解 | 英文（英式） | `UK_George` | 有声书、正式播报 |
| 男声 | 通用 / 助手 | 英文（美式） | `US_James` | 日常对话、英文朗读（`mlx-audio` 默认） |

<details>
<summary>展开查看完整共用音色目录（英文补充、33 个常规中文音色、49 组带情感后缀音色）</summary>

完整官方说明请参阅上游 [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)。

- 英文音色另含 `UK_Charlotte`（女声，英式，旁白 / 讲述，适合有声书与慢节奏旁白）。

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

#### 带情感后缀的中文音色（49 组，共 197 个调用名称）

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
---

## 第四部分：FAQ（按现象查询如何控制）

| 听到的现象 | 可能的原因 | 建议的调整方法 |
| :--- | :--- | :--- |
| 对话回复里把 `[The host sighs]` 或 `（笑着说）` 念了出来 | 使用了没有白名单限制的英文或中文系统提示词，Thinker 自己编造了未登记的标签 | 改用中文 `system_prompt`，并在里面明确列出 14 个官方标签白名单，要求不要自造标签 |
| 绑定某个声纹直调 Talker 跑情绪 JSON 没有变化 | `Ming-3.0-audio-tiny (9.3B)` 的 Talker 在绑定声纹下对强情绪 JSON 响应较弱 | 不需要固定声纹时改为 `use_zero_spk_emb=True`；必须固定声纹时换用 `Ming-3.0-tts-tiny (7.9B)` |
| 用中文多属性 JSON 生成的声音特别尖细 | 中文高基频模板容易导致基频异常偏高 | 改用英文提示词或英文 JSON 模板 |
| 用纯文本风格描述读长文章时，后半段出现乱码或一直重复 | 风格指令跳过了底层约 24 字的自动切分，超出单次缓存上限 | 先在外部按短句切分再调用，或者换用 `Ming-3.0-tts-tiny (7.9B)` 的两步参考做法 |
| 克隆中文长文时，偶尔听到比较明显的吸气或换气声 | 模型在短句起止处生成的呼吸声偏重 | 对个别异常句段更换随机种子重新生成，或改用 `Ming-3.0-tts-tiny (7.9B)` 的短句切分方案 |
| 语音识别传 `hotwords=[...]` 报错 | `Ming-3.0-audio-tiny (9.3B)` 不支持数组型 `hotwords` 参数 | 改为在 `text` 参数中拼接 `Hotwords: 词1, 词2` |

---

## 相关文档

- 本地部署指南：[Ming-3.0-audio-tiny (9.3B) 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny-zh.ipynb)
- 同系列其他模型指南：[Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb) · [Ming-3.0-tts-0.5B 使用与提示词指南](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb)
