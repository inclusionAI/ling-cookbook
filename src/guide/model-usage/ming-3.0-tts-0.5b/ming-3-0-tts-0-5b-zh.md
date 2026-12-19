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

# Ming-3.0-tts-0.5B 使用与提示词指南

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
> 在 GitHub 网页端浏览 `.ipynb` 文件时，内嵌的 `<audio>` 播放器会被自动过滤。如果希望在网页端直接播放全部试听音频，可以通过 [nbviewer 在线查看本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb)，或者在本地 JupyterLab 中打开。

> [!TIP]
> 本指南记录的是一些常见的使用技巧与经验，并非适用于所有场景的唯一最佳实践。如果计划在正式工作中使用，可以在 [ant-ling.com](https://www.ant-ling.com/) 或 [maas.antdigital.com/models](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测，验证不同方案的效果。

本指南面向已经部署好 `Ming-3.0-tts-0.5B` 的开发者，整理了它的适用场景、提示词与参数技巧以及能力边界。如果你还没有完成环境安装，请先阅读 [Ming-3.0-tts-tiny (7.9B) 与 Ming-3.0-tts-0.5B 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb)。

---

## 第一部分：问题和背景

`Ming-3.0-tts-0.5B` 是一个参数量约 0.5B 的稠密语音合成模型，特点是体积小（磁盘约 2.8 GB，内存峰值约 3 GB）、加载和生成速度快，适合内存紧张的设备或对延迟敏感的场景。

和纯文本模型相比，语音模型的输出效果更容易受任务类型和输入写法影响。为了在具体任务上拿到符合预期的结果，往往需要结合参考音频、提示词写法和参数多试几次；如果对细腻的语气过渡有更高要求，也可以考虑改用 `Ming-3.0-tts-tiny (7.9B)`。

本指南基于以下模型与框架编写：

- 模型：`Ming-3.0-tts-0.5B` 的 BF16 全精度版本
- 框架：`mlx-audio 0.6.11`

---

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 准备克隆用的参考音频 | 准备 5 到 10 秒、44.1 kHz 及以上的干净单人干声，语义完整、无截幅，峰值在 -6 至 -3 dBFS，保留原录音前后约 300 毫秒自然底噪留白（若原片已紧裁则保持紧裁） | 使用削波截幅、带背景音的参考，或在参考音频末尾人为拼接纯数字零静音 | `Ming-3.0-tts-0.5B` 会直接沿着参考音频末尾的声学状态继续生成。如果参考音频发生截幅，输出容易发炸失真；如果在末尾人为补上纯数字零静音，容易带出高频杂音并拉低质量，改用原录音自然底噪留白或紧裁会明显更稳 |
| 克隆音色并朗读长文章 | 保持默认的 `raw_text=False`，直接传入整篇中文长文与原始 `ref_audio`、`ref_text` | 把上一段生成的音频拼回 `ref_audio` 里再次输入，或者手工切成 100 字以上的长段 | 默认模式会自动按约 24 字短句切分并固定使用原始参考。如果把上一段音频拼回参考，容易中途变声或陷入复读；如果手工切成长段，每段末尾容易出现电音或金属音 |
| 没有参考音频，用文字描述朗读长文章 | 改用 `Ming-3.0-tts-tiny (7.9B)` 先生成第一句固定参考的做法 | 直接把风格指令和整篇长文一起传给 `Ming-3.0-tts-0.5B` | 风格指令会跳过底层的自动切分，容易触及长度上限。如果直接把长文和风格指令一起传入，音频通常会在约 10 秒处被直接截断 |
| 带气声角色、杂音敏感或从零捏音色 | 优先改用 `Ming-3.0-tts-tiny (7.9B)`；若希望在 `Ming-3.0-tts-0.5B` 上用定制音色跑长文，只迁移干净、气声不重的旁白参考 | 在 `Ming-3.0-tts-0.5B` 上直接用文字捏重气声角色，或把重气声参考喂给它克隆 | 在轻柔气声和细腻尾音上，`Ming-3.0-tts-0.5B` 容易放大高频杂音。改用 `Ming-3.0-tts-tiny (7.9B)` 可以明显减少这类杂音，而把干净无重气声的旁白参考迁移给 `Ming-3.0-tts-0.5B` 跑长文则比较稳定 |
| 情绪与风格控制 | 用于轮廓分明的大情绪（如说书、愤怒、高能量）时，通过 `instruct=ming3_instruction(style=...)` 传入风格描述并开启 `use_zero_spk_emb=True` | 用来做细腻的悬疑气声、深夜温柔电台或讽刺语气 | 受限于约 0.5B 的参数规模，模型更擅长幅度大的情绪变化。如果强行要求细腻过渡或复杂反讽，听起来往往不够自然 |
| 停顿与局部发声 | 直接在正文中使用标准标点和 14 个官方半角方括号标签（无需参考音频） | 自己编写 `[Pause]`、`(laughter)` 或要求只重读某一个指定汉字 | 词表里没有未登记的标签，且模型不支持单字级规则。如果自行编写括号说明，会被直接念出；如果要求只重读某个汉字，通常不会按预期生效 |
| 跨语种复刻音色 | 用于中文参考音转英文或日语，或者内置英伦音色 `UK_George` 转日语 | 用于英文或日语参考音转中文并期待标准中文发音 | 跨语种效果在不同方向上并不对称。如果用英文或日语参考音读中文，通常会带有比较明显的外国口音 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 克隆参考音频，稳定朗读一篇中文长文章，同时希望调用简单、内存占用低。 | 参考准备：整理为 5 到 10 秒、44.1 kHz 干声，无截幅、峰值 -6 至 -3 dBFS，前后保留原录音自然底噪（不要在末尾补纯数字零）<br>参数设置：保持默认 `raw_text=False`，直接传入全文，无需手动切分 |
| 想用低内存的 `Ming-3.0-tts-0.5B` 稳定朗读定制旁白长文。 | 先捏音：用 `Ming-3.0-tts-tiny (7.9B)` 批量捏出干净、气声不重的 5 到 10 秒旁白干声并规范保存<br>跨模型克隆：把这条参考音频传给 `Ming-3.0-tts-0.5B`，保持默认 `raw_text=False` 直接传入全文 |
| 克隆参考音频，同时希望带入细腻的悬疑、温柔或带气声的定制角色。 | 模型选择：优先换用 `Ming-3.0-tts-tiny (7.9B)`（可明显减少气声题材下的高频杂音，细腻过渡也更自然） |
| 不提供参考音频，快速生成大情绪、高能量的朗读或原型。 | 参数设置：开启 `use_zero_spk_emb=True`，通过 `instruct=ming3_instruction(style=...)` 传入风格描述<br>提示词：写简短明确的情绪描述 |
| 精确描述用户的发音习惯（例如让英语中的 `/t/` 爆破音更清晰），或做日常英语合成。 | 提示词：用简洁具体的英文描述目标发音习惯和咬字方式 |

---

## 第三部分：分节叙述

### 3.1 用文本描述做出明显的情绪起伏

在 `mlx-audio 0.6.11` 中，`Ming-3.0-tts-0.5B` 支持 `use_zero_spk_emb=True`。在不需要固定特定说话人时，通过 `instruct=ming3_instruction(style=...)` 传入风格描述并开启该参数，模型对愤怒、高能量说书这类轮廓分明的指令响应很直接。

需要注意的是，`Ming-3.0-tts-0.5B` 通过 `instruct=ming3_instruction(...)` 传入风格指令，而不是沿用 `Ming-3.0-tts-tiny (7.9B)` 的 `task=` 或 `style=` 参数；如果直接传 `task=`、`style=` 或 `seed=`，框架会直接忽略且不报错（需要固定随机结果时，请在调用前使用 `mx.random.seed(...)`）。

```{code-cell}
# 用途：演示 Ming-3.0-tts-0.5B 的 BF16 全精度版本通过 instruct=ming3_instruction(style=...) 与 use_zero_spk_emb=True 生成高能量说书语气。
# 关注点：不要传 task=、style= 或 seed=（会被框架直接忽略）；固定随机种子请提前调用 mx.random.seed(42)。
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.models.bailingmm.bailingmm import ming3_instruction
from mlx_audio.tts.utils import load_model

tts_05b = load_model("mlx-community/Ming-3.0-tts-0.5B-bf16")

demo_text = "推开那扇老旧的木门，屋里静得出奇，只有墙角那座挂钟还在慢悠悠地滴答作响。"
inst = ming3_instruction(style="传统评书说书人口吻，情绪饱满，抑扬顿挫明显，节奏有张力。")

mx.random.seed(42)
res_style = next(tts_05b.generate(
    demo_text,
    instruct=inst,
    use_zero_spk_emb=True,
    lang_code="zh",
    cfg_scale=2.0,
    ddpm_steps=15,
    temperature=0.3,
))
sf.write("05b_style_storyteller.wav", np.array(res_style.audio, dtype=np.float32), res_style.sample_rate)
```

但需要留意它的边界：虽然它的音高和音量变化幅度可以很大，但实际听起来，它在音色质感、吐字顺滑度以及细腻情绪过渡（如深夜温柔、低沉悬疑、反讽调侃）上弱于 `Ming-3.0-tts-tiny (7.9B)`，更适合作为低资源、低延迟的轻量替代方案。

+++

### 3.2 停顿、副语言标签与发音习惯

`Ming-3.0-tts-0.5B` 不需要提供参考音频，就可以直接在正文里触发官方 14 个区分大小写的半角方括号标签：

`[Breathing]`、`[Cough]`、`[Sigh]`、`[Laughter]`、`[Uhm]`、`[Surprise-ah]`、`[Surprise-oh]`、`[Dissatisfaction-hnn]`、`[Confirmation-en]`、`[Question-ei]`、`[Question-ah]`、`[Question-en]`、`[Question-oh]`、`[Question-huh]`。

停顿同样依赖标准的中文逗号、句号和双省略号 `……`。如果你想描述特定的发音习惯（例如在英语中强化 `/t/` 等清脆爆破音），在英文提示词里直接写明通常会更有效。

+++

### 3.3 长文本语音合成

在 `mlx-audio 0.6.11` 中，给 `Ming-3.0-tts-0.5B` 传入 `ref_audio` 与 `ref_text` 并保持默认的 `raw_text=False` 时，模型会自动把整篇中文长文按约 24 字短句切分，并且每一段都固定复用最初的原始参考音频。这种默认行为不仅省事，而且比手工切成 100 字以上的长段更干净（手工切成长段容易在每段末尾出现轻微电音或金属音）。

```{code-cell}
# 用途：演示 Ming-3.0-tts-0.5B 的 BF16 全精度版本在默认模式（raw_text=False）下直接克隆并朗读 407 字中文长文。
# 关注点：不需要手工切分文章，也不要把上一段生成音频拼回 ref_audio；模型底层会自动按短句切分并固定复用最初的参考音频。
from mlx_audio.tts.utils import load_model
import mlx.core as mx
import numpy as np
import soundfile as sf

tts_05b = load_model("mlx-community/Ming-3.0-tts-0.5B-bf16")

article = (
    "在漆黑冰冷的数千米深海海底，阳光根本无法穿透，绝大多数区域看起来像一片寂静的荒漠。"
    "然而在板块交界处的海底裂谷附近，科学家却发现了被称为深海热液喷口的奇特地质景观。"
    "海水沿着地壳裂缝向下渗透，接触到炙热的岩浆房后，温度会迅速升高到三百摄氏度以上。"
    "在巨大的海底水压下，这些滚烫的海水不会沸腾，而是溶解了岩石中的铁、铜和硫化物。"
    "随后富含矿物质的流体重新喷涌而出，一旦遇上接近冰点的周围海水，矿物质便瞬间沉淀。"
    "经过成百上千年的堆积，喷口周围会慢慢长出高耸的烟囱状结构，不断向外冒出黑色烟雾。"
    "最令人惊讶的是，在这片剧毒且没有光线的极端环境里，竟然聚集着极为繁盛的生命群落。"
    "这里的底层生产者不是植物，而是能够利用硫化氢进行化能合成的特殊细菌与古菌。"
    "巨型管虫、盲虾和白色海蟹依靠这些微生物提供能量，构成了一套完全独立于太阳的食物网。"
    "正因如此，深海热液喷口也为天体生物学家研究木卫二等冰封卫星的海洋生命提供了线索。"
)

ref_wav = "../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"
ref_txt = "大家好，我是杨一恒，Edmund Yeo，我是马来西亚的导演。"

# 对应下方输出表【示例 1 / 推荐】：默认 raw_text=False 直接输入全文（试听：lf-04-do-05b-full-auto.mp3）
mx.random.seed(42)
res = next(tts_05b.generate(
    article, ref_audio=ref_wav, ref_text=ref_txt, lang_code="zh",
    cfg_scale=1.8, ddpm_steps=15, temperature=0.2,
))
sf.write("05b_longform_auto.wav", np.array(res.audio, dtype=np.float32), res.sample_rate)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 1 | 默认 `raw_text=False` 直接输入全文（407 字） | 推荐（默认方案） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/lf-04-do-05b-full-auto.mp3"></audio><br>[lf-04-do-05b-full-auto.mp3](../../../resources/assets/model-usage/ming-3.0-speech/lf-04-do-05b-full-auto.mp3) | 完整输出 75.88 秒，底层自动按短句切分并固定使用原始参考，收尾干净 |

有两条红线必须避开：

- 不要把上一段生成的音频拼回 `ref_audio`：否则容易出现中途变声，甚至陷入长时间的复读循环。
- 不要把纯文本风格描述和长文一起传入：检测到风格指令时会跳过约 24 字自动切分，容易在约 10 秒处被直接截断。

+++

### 3.4 参考音频准备与跨模型捏音

给 `Ming-3.0-tts-0.5B` 准备克隆参考音频时，整体沿用 5 到 10 秒、44.1 kHz 及以上、无背景音、无截幅、语义完整且峰值电平在 -6 至 -3 dBFS 的标准，但要特别注意一条细节：

- 不要在参考音频末尾人为拼接纯数字零静音：`Ming-3.0-tts-0.5B` 会直接以参考音频末尾作为续写历史。如果用 `np.zeros()` 在末尾补 300 毫秒全零静音，长文输出容易出现高频杂音偏重、质量下降；应直接保留原录音自带的约 300 毫秒自然底噪留白，或者用与原录音匹配的极低底噪补齐（若原片本身已紧裁，保持紧裁也比补纯数字零更稳）。
- 跨模型捏音的适用边界：如果需要从零设计一个新音色，建议先用 `Ming-3.0-tts-tiny (7.9B)` 批量捏音挑选。如果挑出的是一条干净、吐字清晰、气声不重的旁白干声，把它规范整理后交给 `Ming-3.0-tts-0.5B` 跑长文，可以兼顾自定义音色与低内存占用；但如果挑出的是带明显气声或轻柔尾音的声线，建议留在 `Ming-3.0-tts-tiny (7.9B)` 内续写，不要迁移给 `Ming-3.0-tts-0.5B`，否则容易放大高频杂音。

```{code-cell}
# 用途：演示给参考音频补齐前后 300 毫秒匹配自然底噪（而不是纯数字零），并演示将 Ming-3.0-tts-tiny (7.9B) 捏出的干净男旁白喂给 Ming-3.0-tts-0.5B 读长文。
# 关注点：对比下方示例 2A（末尾补纯数字零）与示例 2B（补匹配自然底噪）的杂音差异；示例 3 展示干净无重气声参考跨模型迁移到 Ming-3.0-tts-0.5B 的长文效果。
def pad_with_roomtone(x: np.ndarray, sr: int = 44100, pad_ms: int = 300, peak_dbfs: float = -4.5) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1e-9:
        x = np.clip(x * ((10.0 ** (peak_dbfs / 20.0)) / peak), -0.99, 0.99).astype(np.float32)
    pad_n = int(sr * pad_ms / 1000.0)
    rng = np.random.default_rng(42)
    quiet = float(np.clip(np.percentile(np.abs(x), 8) * 0.25, 1e-5, 10.0 ** (-52.0 / 20.0)))
    lead = rng.standard_normal(pad_n).astype(np.float32) * quiet
    tail = rng.standard_normal(pad_n).astype(np.float32) * quiet
    return np.concatenate([lead, x, tail]).astype(np.float32)

# 对应下方对比表【示例 2B / 推荐】：44.1 kHz 规范参考配自然底噪留白（试听：ref-04-do-05b-roomtone-pad.mp3）
# 对应下方对比表【示例 3 / 推荐】：将 Ming-3.0-tts-tiny (7.9B) 捏出的沉稳男旁白喂给 Ming-3.0-tts-0.5B 跑长文（试听：craft-02-do-tiny-narrator-to-05b.mp3）
# mx.random.seed(42)
# res_transfer = next(tts_05b.generate(article, ref_audio="tiny_narrator_clean.wav", ref_text=narrator_txt, lang_code="zh", cfg_scale=1.8, ddpm_steps=20, temperature=0.25))
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 2A | 参考前后人为拼接 300 毫秒纯数字零（250 字长文） | 基线（不推荐） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-04-dont-05b-zero-pad.mp3"></audio><br>[ref-04-dont-05b-zero-pad.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-04-dont-05b-zero-pad.mp3) | 尾部纯零输入续写历史，杂音相对偏多 |
| 示例 2B | 参考前后保留 300 毫秒匹配自然底噪（250 字长文） | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/ref-04-do-05b-roomtone-pad.mp3"></audio><br>[ref-04-do-05b-roomtone-pad.mp3](../../../resources/assets/model-usage/ming-3.0-speech/ref-04-do-05b-roomtone-pad.mp3) | 声音更干净，音色稳定 |
| 示例 3 | 用 `Ming-3.0-tts-tiny (7.9B)` 捏出干净沉稳男旁白后喂给 `Ming-3.0-tts-0.5B` 读 250 字长文 | 推荐（跨模型方案） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/craft-02-do-tiny-narrator-to-05b.mp3"></audio><br>[craft-02-do-tiny-narrator-to-05b.mp3](../../../resources/assets/model-usage/ming-3.0-speech/craft-02-do-tiny-narrator-to-05b.mp3) | 干净无重气声的参考跨模型迁移表现稳定 |

+++

### 3.5 跨语种复刻音色与模型边界

- 中文参考音转英文或日语，以及内置英伦音色 `UK_George` 指定 `lang_code="ja"` 说日语，整体表现稳定。
- 英文或日语参考音转中文在 `Ming-3.0-tts-0.5B` 上口音较重。如果确实需要外语参考音读中文，建议改用 `Ming-3.0-tts-tiny (7.9B)`。
- `Ming-3.0-tts-0.5B` 不支持粤语、川渝方言，也不支持多说话人播客对话。

+++

### 3.6 内置预置音色一览

`Ming-3.0-tts-0.5B` 内置了中英文预置音色（使用方式：传入 `voice="<名称>"`，不传参考音频，调用名称需原样传入，不要翻译或修改）。官方推荐优先从 `灵小柔`、`灵楷`、`US_Emma`、`UK_George` 这 4 个音色开始尝试；完整说明可参阅上游 [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)。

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
| 用纯文本风格描述读长文章时，在 10 秒左右突然截断 | 风格指令跳过了底层的自动按短句切分，触及 512 位置缓存上限 | 先在外部拆成短句，或者改用 `Ming-3.0-tts-tiny (7.9B)` 先生成第一句固定参考的做法 |
| 长文章中途突然变声，或者越说越快并不断复读 | 把上一段生成的音频拼回了 `ref_audio` 里再次输入 | 不要把上一段拼回参考音频，直接使用默认 `raw_text=False` 传入全文并只提供最初的原始参考音频 |
| 手工按段落切分后，每段末尾听起来有点电音或金属音 | 单段长度过长（约 100 字以上） | 不要手工切长段，改用默认 `raw_text=False` 触发内置的约 24 字自动切分 |
| 克隆出来的声音偶发杂音，或带气声角色听起来发毛 | 参考音频削波截幅、末尾人为补了纯数字零静音，或气声题材超出轻量模型干净还原范围 | 清理削波并去掉末尾纯数字零静音（保留原录音自然底噪或紧裁）；带气声或对音质要求高时改用 `Ming-3.0-tts-tiny (7.9B)` |
| 细腻的悬疑或温柔语气听起来不够自然 | 受限于约 0.5B 的参数规模本身的表达上限 | 换用 `Ming-3.0-tts-tiny (7.9B)` |
| 英文参考音读中文时外国口音太重 | 跨语种方向不对称，且轻量模型更容易带入原参考音频的口音 | 换用中文干声参考，或改用 `Ming-3.0-tts-tiny (7.9B)` |
| 括号里的说明被直接念出来 | 使用了未登记的标签（如 `[Pause]`、`(laughter)`） | 严格使用第 3.2 节列出的 14 个官方半角方括号标签 |

---

## 参考音频许可与相关文档

- `cc0-ref-zh-edmund.mp3`：CC0 1.0，来源 [File:Edmund Yeo - voice - ch 150127 1828.wav](https://commons.wikimedia.org/wiki/File:Edmund_Yeo_-_voice_-_ch_150127_1828.wav)
- 本地部署指南：[Ming-3.0-tts-tiny (7.9B) 与 Ming-3.0-tts-0.5B 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts-zh.ipynb)
- 同系列其他模型指南：[Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb) · [Ming-3.0-audio-tiny (9.3B) 使用与提示词指南](../ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb)
