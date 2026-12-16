---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 两轮工单里有两个版本，先查哪个？

当一条消息同时列出运行环境和报错版本，直接搜索两个数字很容易浪费请求。也有人升级后再次报错，此时只留一个版本又会漏掉线索。本教程用 Ling-3.0-tiny 判断两版的故障归属。在已知 GitHub 仓库的前提下，程序据此改写检索式，并在一批工单之间分配查询次数。

## 用一张真实工单走完全程

[WheelPicker 的 w078](https://github.com/zyyoona7/WheelPicker/issues/44) 反馈 1.0.9 重复测量时文字可能消失，回退到 1.0.8 后恢复。下一条追问有无其他办法。三份 AI 答卷都选 1.0.9。检索式 `repo:zyyoona7/wheelpicker is:issue "1.0.9"` 在前五条排第 1，首轮模型把这条查询从整批第 105 次提前到第 66 次。

在本教程目录运行下方单元，或把[轻量包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-full-20261216/ling-issue11-full-20261216.zip)解压到空目录，执行 `python -B -S case.py`。Python 3.10+ 标准库即可。`case.json` 保存两条公开发言的摘录、编码结果和搜索响应。程序重新构造候选、计算故障分数及优先级、核验原帖名次，再到整批队列里定位两版。为方便演示，选例要求三份答卷一致、同一发言有多个版本、选对且命中。

```{code-cell} python
import subprocess
import sys

def run(*args):
    output = subprocess.check_output([sys.executable, "-B", "-S", "-X", "utf8", *args],
                                     stderr=subprocess.STDOUT)
    print(output.decode("utf-8"))

run("case.py")
```

`rank` 表示原帖在这次检索前五名中的位置，0 表示未出现。`previous` 和 `current` 表示花到第几次请求才会发出这条查询。两类名次的含义不同。

试着判断下面的入门例子。版本按首次出现顺序排列。`10` 表示只查第一版，`11` 保留两版，`00` 提示先澄清。它是合成的教学示例，训练和外测均未使用。`example.json` 已有对应的 Ling 特征，替换文本后需按文末重新导出。

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```{code-cell} python
run("triage.py")
run("reproduce.py")
```

## 从训练数据到检索式

1. **保留两条发言。** 输入为一行一个 JSON 对象，字段是唯一的 `id` 和按时间排列的 `turns`。只处理恰好两个不同点分版本号。当两条各含一版时，两版分别对应一条消息。有一条同时提到两版时，`focus_pair.py` 合并上下文生成两份视图，依次把非目标版本替换成 `【另版】`。版本可能来自不同组件。真实工单的发言者也可能不同。
2. **一起判断四种状态。** `encode_ling.py` 和 `role.py` 保留每版的证据、文字表示和对照语境。新增 `joint_state.py` 把两个版本标为甲、乙，向冻结的 Ling 多问一次，得到第 18 层、末层表示和四个选项的分数。选项依次为仅甲、仅乙、两者、均无。只看环境列表、建议或升级后正常不算故障。
3. **微调输出层。** `train_sets.py` 用 2,173 张真实工单、2,111 个仓库训练，含 320 张双故障。1,753 张分轮和 420 张含同轮对比的工单分别训练，共 39,994 个可学习系数。基础模型冻结。训练目标含四分类交叉熵、单故障归属和双故障判断。`joint_model.py` 将“仅甲”和“两版”的概率相加得到甲的故障概率，乙同理。`weights.json` 是可直接加载的输出层。前一轮外测已并入开发数据，本轮另取新仓库。
4. **让正确查询更早出现。** 按仓库分五折，使用折外表示的预测和 1,943 张有检索记录的训练工单学习排序。平滑近似排序位置，奖励第一次正确找回、靠前命中和查齐双故障。目标中没有单独奖励延后误查。开发阶段分别比较四组配置，最终参数见 `config.json`。逐单模式用开发阈值决定选择，批量模式严格花完给定预算。
5. **固定外部条件。** 每版优先分过 sigmoid，再乘相同的历史找回率 R。按数字前的字符分档，v 或 V、其他英文字母、其余分别约为 0.147、0.290、0.944，来自固定的 823 对旧记录。同单较低分乘 `1 - 0.75 × 高分`，全局降序，平分按 `SHA256(id|从零开始的位置)` 排。所有方案共用 `repo:所属仓库 is:issue "版本号"`。不按搜索结果改队列。本版每张分轮工单要编码 9 次，同轮对比 11 次，上版分别为 8 和 10 次。实验控制搜索预算，模型计算量有差异。

## 怎样验证提前找回

2026 年 12 月 16 日先固定代码和权重摘要，再冻结 400 个未见仓库各一张工单。240 张分轮提到两版，160 张至少一轮出现两版。按内容定向收集复现、升级等难例，结果不代表线上流量。所有工单均经公开接口核对两条发言的正文摘要与时间。发言可以不相邻。三份独立打乱顺序的同系列 AI 答卷逐版本投票，不提供模型分数或检索结果。共 210 单有明确报障，54 单两版都失败，其中 33 单分轮提到。三份完整判断一致的有 382 单。最后有 170 张原帖可找回，156 张具备严格通过条件。 标签仍可能有共同偏差，完整包的 `blind/` 附人工复标流程。

**普通覆盖**按源工单计数。查的是故障版且在前五条中找回原帖，首次记一分。**严格检索**还要求有明确故障、所有故障版都已命中且没有多查，后续误查会失分。逐单选择的严格通过数使用各自阈值，请求总数可能不同，单独报告。

每个方法在同一批 800 次真实检索上回放全部预算。主指标是 1 至 800 档普通覆盖数的均值。全部查完时普通覆盖必然相同，平均值反映谁查得早。副指标是全档严格均值。下表中的前百均值只看预算 1 至 100，@100 表示恰好查 100 次。`early+R` 是紧邻上版 b4cff330，`native_set+R` 直接使用原生四选一分数。`expanded` 两项用与新版完全相同的训练样本重新拟合规则加字符 SVM，`cal` 表示折内调参。`reduced+R` 保留新训练与排序目标，移除额外的联合提问。

|方法|普通@25|@50|@100|@200|严格@100|前百普通|前百严格|全程普通|全程严格|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|native3+R|18|32|56|89|30|31.750|18.520|119.644|56.426|
|native_role+R|16|32|55|83|34|30.680|18.980|113.791|48.480|
|native_set+R|17|28|43|80|22|25.550|10.520|117.578|52.026|
|rules_svm+R|17|32|65|109|39|33.190|19.920|130.050|65.597|
|calibrated+R|16|36|67|116|37|34.610|20.310|129.143|63.624|
|expanded+R|19|38|66|114|39|36.870|21.280|131.750|66.412|
|expanded_cal+R|19|40|68|113|37|38.200|21.520|131.645|66.093|
|reduced+R|22|42|83|135|54|43.690|27.440|140.105|80.243|
|projection+R|22|43|81|131|56|42.810|30.070|137.646|86.454|
|transfer+R|22|42|81|130|53|42.850|27.070|138.734|80.016|
|report+R|21|44|83|130|52|42.680|25.200|138.660|78.316|
|early+R|22|42|81|130|54|42.610|29.880|138.994|85.299|
|**new+R**|**22**|**43**|**82**|**129**|**54**|**42.900**|**26.530**|**138.482**|**79.978**|

```{code-cell} python
from triage import read
from evaluate_triage import report

budget = 100
summary, curves = report(read("snapshot.json"))
print("method            mean 1..100   covered   strict")
for name in ("head1053+R", "early+R", "native_set+R", "rules_svm+R", "calibrated+R",
             "expanded_cal+R", "first+R", "reduced+R", "new+R"):
    counts = curves[name]
    early = summary["methods"][name]["early"]
    print(f"{name:18} {early:10.2f} {counts['covered'][budget]:9} {counts['strict'][budget]:8}")
```

**首轮结论**　四选一方案超过四个规则加 SVM 对照，但相对上版全程普通覆盖差 -0.511 [-2.480, +1.317]，严格差 -5.321 [-8.449, -2.420]。进一步去掉联合提问重训，普通均值反而为 140.105。首轮模型与它的差为 -1.623 [-2.923, -0.434]。据此，后续修正版取消了额外提问。表中 `projection` 换回上版排序权重，`transfer` 借用去掉联合提问的排序权重，`report` 直接使用故障分数。

|对照|全程普通差及 95% 区间|全程严格差及 95% 区间|普通胜 / 平 / 负档数|
|---|---:|---:|---:|
|early+R|-0.511 [-2.480, +1.317]|-5.321 [-8.449, -2.420]|332 / 143 / 325|
|rules_svm+R|+8.432 [+3.796, +13.225]|+14.380 [+8.094, +20.401]|774 / 25 / 1|
|calibrated+R|+9.340 [+4.970, +13.869]|+16.354 [+10.450, +22.489]|713 / 85 / 2|
|expanded+R|+6.732 [+2.407, +11.230]|+13.565 [+7.724, +19.449]|733 / 61 / 6|
|expanded_cal+R|+6.837 [+2.697, +11.057]|+13.885 [+8.257, +19.607]|717 / 80 / 3|

首轮模型逐单模式通过 101 单，上版通过 86 单，分别用了 251 和 229 次查询。不能将其当成同预算收益。关掉 R 后相对上版全程普通差仍为 -0.466 [-2.664, +1.595]。

区间来自按仓库配对、有放回抽样 5,000 次，种子 20261216。每次带上同一仓库的两次查询并重新算预算。按预先写入 `protocol.txt` 的内部标准，只有对上版和四个规则加 SVM 对照的五个双侧 95% 区间下界均大于零，才称该指标在整体预算上稳定领先。各区间未校正多重比较。800 档预算相互关联。

### 严格检索多出的分来自哪里

相对上版，首轮让 88 张可找回的工单更早命中，81 张更晚，1 张不变，净晚 409 个查询位置。单故障正确查询贡献 -0.706 单，额外查询时间贡献 -5.824 单，查齐双故障贡献 +1.209 单，合计 -5.321。额外查询提前消耗了严格得分。本轮差值为负，不能解读成正收益的百分比。

`timing.py` 对单故障分别替换正确和多余查询的时间，将两种替换顺序的边际变化平均。双故障单独计算查齐的时刻。三项相加必须等于严格均值差。时间分解描述观察到的队列变化，不能单独证明因果。

```{code-cell} python
run("timing.py", "--baseline", "early+R")
```

### 排除原帖之后还能找到有用的工单吗？

沿用相同的 800 次查询和排序，在前五条中跳过原帖，只评第一张不同工单。另三份打乱顺序的 AI 答卷只看对话、版本与目标摘录。相同具体故障或可直接使用的修复、复现证据才算相关。版本相同不足以计分。源版本还须确有故障。无结果或证据不足记零，绝不顺延挑下一张。每张源工单最多算一次。

800 次中 480 次没有异帖，320 次可取到不同工单，涉及 311 张异帖，其中 16 次无可用摘录。43 次被判相关，同时满足源版本受影响的有 12 次，共覆盖 11 张源工单。限制异帖在第二条发言前已创建后覆盖 7 张。全程跨工单普通均值为 8.363，上版 8.148，差 +0.215 [-0.225, +0.641]，证据不足以判定稳定领先。

例如 [Topit #14](https://github.com/lihaoyun6/Topit/issues/14) 报告从 0.1.4 起设置窗口打不开。[另一张工单 #10](https://github.com/lihaoyun6/Topit/issues/10) 的标题是快捷键异常，评论还提到同一版本打开设置失败。三份相关性答卷均认可，查询从第 41 次提前至第 26 次。

目标可能晚于源对话，摘录也可能使用之后的评论。这是当日快照的检索验证，不能推断历史时点可用性、完整召回率或实际解决率。

### 看一次退步

[w084](https://github.com/FIRHQ/flow.ci/issues/102) 同时出现本地配置的 2.14.1 和提示里的 2.10。三份答卷按多数票把问题归在前者。首轮模型第 482 次才查到，比上版的第 234 次晚。实际支持中，遇到配置版本与运行时版本矛盾，值得先确认两者分别指什么。

## 第二次实验　让新证据有机会提前次选查询

首轮 400 单用于分析失败和选择修正版，不能再给修正版打外测分。第二次冻结了另外 280 个仓库，100 张分轮、180 张同轮对比，152 张明确故障，其中 43 张双故障。两次样本构成不同，分别计分。

修正版取消额外联合提问，沿用上版的 8 或 10 个编码输入。对故障、恢复、建议等线索分别看版本所在短句、版本前后、附近上下文和全文。`context_head.py` 用原有 2,173 张训练工单把这些特征和 Ling 表示一起训练为四分类输出层。先比较了 18 组配置，再在首轮 400 单上比较分数融合和优先级限制。确定方案后锁定参数与代码，第二批只作验证。`revise.py` 以 0.65 和 0.35 合并新旧故障对数几率，用上版同一组排序权重。如果上版认为某版更不可能发生故障，它在乘 R 之前的优先分至少保留上版值。经调度、竞争后实际位置仍可能变化。

本节 `new+R` 指修正版。`direct` 只用新输出层，`ling_only` 和 `cue_only` 分别去掉局部线索和 Ling 表示后重训，三者均不与上版融合，也不限制优先级。`no_floor` 使用融合，去掉限制。原生、上版和四个规则加 SVM 与首轮定义相同。全程是 1 至 560 档。

|方法|普通@25|@50|@100|@200|严格@100|前百普通|前百严格|全程普通|全程严格|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|native3+R|23|40|63|85|35|38.670|19.430|91.079|40.612|
|native_role+R|21|37|53|79|32|32.680|16.730|84.479|32.438|
|rules_svm+R|18|34|56|91|31|31.320|16.870|92.682|40.812|
|calibrated+R|19|34|55|88|32|31.570|17.000|91.870|38.763|
|expanded+R|19|37|61|94|34|34.760|19.410|94.970|42.543|
|expanded_cal+R|18|38|65|91|37|35.450|19.490|94.679|41.377|
|cue_only+R|20|34|71|93|46|36.520|25.300|95.943|54.123|
|ling_only+R|25|46|84|104|54|45.120|29.170|102.864|58.846|
|direct+R|24|46|83|109|54|44.850|29.940|103.293|61.795|
|no_floor+R|23|45|82|106|55|44.250|29.940|102.886|61.227|
|early+R|24|45|80|103|53|43.800|28.670|101.975|56.964|
|**new+R**|**23**|**45**|**82**|**105**|**55**|**44.250**|**29.940**|**102.475**|**58.741**|

|对照|全程普通差及 95% 区间|全程严格差及 95% 区间|普通胜 / 平 / 负档数|
|---|---:|---:|---:|
|early+R|+0.500 [-0.912, +1.871]|+1.777 [+0.118, +3.539]|204 / 265 / 91|
|rules_svm+R|+9.793 [+5.984, +13.887]|+17.929 [+12.696, +23.411]|451 / 47 / 62|
|calibrated+R|+10.605 [+6.779, +14.743]|+19.979 [+14.330, +25.686]|488 / 43 / 29|
|expanded+R|+7.505 [+3.827, +11.188]|+16.198 [+11.168, +21.334]|434 / 43 / 83|
|expanded_cal+R|+7.796 [+4.170, +11.470]|+17.364 [+11.989, +22.686]|448 / 46 / 66|
|direct+R|-0.818 [-1.768, +0.004]|-3.054 [-5.052, -1.020]|97 / 224 / 239|
|cue_only+R|+6.532 [+3.539, +9.673]|+4.618 [-0.439, +9.966]|476 / 20 / 64|
|ling_only+R|-0.389 [-1.766, +0.777]|-0.105 [-1.866, +1.659]|98 / 264 / 198|
|no_floor+R|-0.411 [-0.805, -0.045]|-2.486 [-3.755, -1.221]|33 / 351 / 176|

普通覆盖未达到五项区间门槛，严格检索达到门槛。首次命中有 73 张提前、52 张延后。相对上版，单故障查对时间贡献 +0.404 单，查齐两版贡献 +0.455 单，额外查询时间贡献 +0.917 单，合计 +1.777 单。按净增量计算，前两项合占 48.4%，额外查询时间占 51.6%。正负分项互相抵消时，比例会超出 0 至 100%。

**去掉 Ling 会怎样？** 事后用 `paired_extra.py` 做了补充比较。直接使用新输出层与只看局部线索的重训模型相比，全程普通多 7.35 单，95% 区间为 [4.30, 10.59]，严格多 7.67 单 [3.61, 12.06]。修正版拿掉 R 后对上版普通差 +0.47 [-1.11, 2.02]，严格差 +1.96 [0.15, 3.89]。这几项没有用于重新选模型。

直接使用新输出层的普通和严格均值更高，但相对上版的严格差 +4.83 单中，约 88.5% 来自推迟无关查询。保留预先指定的修正版作为本批主结果。锁定预测后，回放代码补入仅用 R 的诊断行，并修复元组与数组比对。完整包保留修改前文件，`verify_lock.py` 检查改动范围。

```{code-cell} python
run("reproduce.py", "--followup")
```

离线打开 `followup.html` 逐单核对第二批。执行 `python -B -S reproduce.py --followup --bootstrap` 重算区间。完整包执行 `python -B revise.py --refit --bootstrap` 从缓存重训，或 `python -B -S revise.py --query --budget 10` 打印队首。换自己的输入时，在文末生成 `mine.bin` 和可选的 `mine-role.bin`，以 `python -B -S revise.py --inputs mine.jsonl --states mine.bin --projects projects.json --budget 1` 代替首轮推理，含同轮比较时加 `--roles mine-role.bin`。可以跳过 `joint_state.py`。第二批未开展新的异帖盲判。

## 本地复现与维护

- **核对查询。** 轻量包内运行 `python -B -S reproduce.py`，验证摘要、28 个测试和预算回放。离线打开 `coverage.html`，切换原帖和跨工单，拖动预算，逐条看赢和输的实例。`python -B -S evaluate_triage.py --budget 50 --bootstrap` 重算差值区间。
- **从缓存重训。** 单独解压[完整包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-full-20261216/ling-issue11-full-cpu-20261216.zip)。在独立环境安装 CPU 版 PyTorch 2.9.1 和 NumPy。参考环境为 Python 3.13.5。运行 `python -B reproduce.py --refit --bootstrap`，重算两分支、有无联合提问、各 SVM、全部预测和请求。硬件可能导致末位数值差异，脚本另验所有排序和逐单决定。`python -B audit.py` 用另一套 NumPy 实现核对原帖检索与区间。
- **复核一条证据。** 完整包内运行 `python -B -S cross_score.py --bootstrap`，离线对照第一条非原帖、三票、队列和区间。`cross/links.jsonl` 提供目标链接、时间及证据摘要，未转载异帖原文。`python -B -S verify_source.py --id w078` 可联网检查源发言。正文被编辑会导致校验失败。遇到匿名限额，可在已登录的 GitHub CLI 环境加 `--gh`。
- **定位意外差异。** 先核对 `python -B -S verify_lock.py` 与输入顺序，检查 `*.meta.json` 和二进制缓存是否来自同一次导出。换数据使用新目录，保留原始包便于对照。`report/` 收录全档曲线、时间分解、不同读者和去掉 R 的结果，`variation.json` 收录分组重训。权重、缓存及复现说明在[同一版本](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-full-20261216)。

## AI 使用说明

使用 Codex 辅助编写清洗、训练、评测和测试。第一次看严格指标时，推迟错误查询也会显得更好。因此把第一次正确找回列为主指标，并将双故障查齐单算。AI 还承担了独立盲判。公开源链接、投票和可改判的离线工具用于暴露误判风险。

## 从基座导出新特征

先查看[官方模型](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)的自定义代码，再决定是否运行。实测 Linux、Python 3.10、CUDA 11.8、单卡 A40、NF4 双重量化和 BF16。400 单外测的三个编码任务合计耗时 676.42 秒，峰值预留 10,840 MiB。设好环境变量 `RECIPE_GPU` 为所用卡的 UUID。把上面示例保存为 UTF-8 的 `mine-raw.jsonl`，一行一对，替换命令里的仓库名。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python -B -S -X utf8 focus_pair.py mine-raw.jsonl > mine.jsonl
python encode_ling.py --model "$MODEL" --inputs mine.jsonl --output mine.bin
python joint_state.py --model "$MODEL" --inputs mine.jsonl --output mine-state.bin
args=()
if grep -q '【另版】' mine.jsonl; then
  python role.py --model "$MODEL" --inputs mine.jsonl --output mine-role.bin
  args=(--roles mine-role.bin)
fi
python -B -S triage.py --inputs mine.jsonl --states mine.bin --joint-states mine-state.bin "${args[@]}" --repo owner/project
```

加 `--budget 1` 只看队首请求。省略预算则按每单阈值输出，查询总量可能不同。多仓库时用 `--projects projects.json` 代替 `--repo owner/project`，映射形如 `{"demo1":"owner/project"}`。改动输入或顺序后，重新导出到新路径。命令输出检索式，不自动发出搜索。

在完整包中可以重建本版使用的特征。最后一步核对选择与排序。历史对照沿用存档，硬件、量化和分批方式可能影响数值。

```bash
mkdir -p fresh
cp records/*.json records/*.jsonl fresh/
for part in dev j adapt z test; do
  python encode_ling.py --model "$MODEL" --inputs "fresh/$part-inputs.jsonl" --output "fresh/$part.bin"
done
for part in adapt z test; do
  python role.py --model "$MODEL" --inputs "fresh/$part-inputs.jsonl" --output "fresh/$part-role.bin"
done
for part in all test; do
  python joint_state.py --model "$MODEL" --inputs "fresh/$part-inputs.jsonl" --output "fresh/$part-state.bin"
done
python train_sets.py --data fresh --output trained.json
python train_sets.py --data fresh --without-state --output fresh/matched.json
python -B comparison.py --data fresh --weights trained.json --output scored.json
python -B -S evaluate_triage.py --data fresh --predictions scored.json
```

[上一版 b4cff330](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-early-20261216) · [早期生成式 QLoRA](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
