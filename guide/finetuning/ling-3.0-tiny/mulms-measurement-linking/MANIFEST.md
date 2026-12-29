# Research Output Manifest

本表统一使用 UTC。校验值见 SHA256SUMS。

| Timestamp | Skill | File | Stage | Description |
|---|---|---|---|---|
| 2026-12-21 02:30 | /experiment-plan | .gitattributes | implementation | 锁定换行格式 |
| 2026-12-21 02:30 | /experiment-plan | .gitignore | implementation | 排除本地数据与大文件 |
| 2026-12-21 02:30 | /experiment-plan | METHODS.md | implementation | 指标口径与方法边界 |
| 2026-12-21 02:30 | /experiment-plan | README.md | implementation | 场景、复现顺序和结果 |
| 2026-12-21 02:30 | /experiment-plan | attention.py | implementation | 可训练的末层查询与整句缓存 |
| 2026-12-21 02:30 | /experiment-plan | audit.py | implementation | 证据回查、路径与配对比较 |
| 2026-12-21 02:30 | /experiment-plan | baselines.py | implementation | 最近规则与逻辑回归 |
| 2026-12-21 02:30 | /experiment-plan | checks.py | implementation | 编号、分布、负例和重叠核对 |
| 2026-12-21 02:30 | /experiment-plan | contrast.py | implementation | 指代与角色交换的合成对照 |
| 2026-12-21 02:30 | /experiment-plan | corpus.py | implementation | 下载、校验、筛选与实体定位 |
| 2026-12-21 02:30 | /experiment-plan | domain.py | implementation | 七折留领域实验 |
| 2026-12-21 02:30 | /experiment-plan | download.py | implementation | 获取固定版本模型 |
| 2026-12-21 02:30 | /experiment-plan | encode.py | implementation | 无标签提示编码 |
| 2026-12-21 02:30 | /experiment-plan | evaluate_adapter.py | implementation | 无隐藏缓存的独立复评 |
| 2026-12-21 02:30 | /experiment-plan | examples.jsonl | implementation | 四条合成样例 |
| 2026-12-21 02:30 | /experiment-plan | experiment.py | implementation | 基座与微调阶段入口 |
| 2026-12-21 02:30 | /experiment-plan | extract.py | implementation | 顺序恢复与冻结层缓存 |
| 2026-12-21 02:30 | /experiment-plan | infer.py | implementation | 新样本完整模型推理 |
| 2026-12-21 02:30 | /experiment-plan | lesson.py | implementation | 四道判断题和单题损失重放 |
| 2026-12-21 02:30 | /experiment-plan | ling.py | implementation | 显存保护、量化模型与可微后缀 |
| 2026-12-21 02:30 | /experiment-plan | metrics.py | implementation | 严格有向关系评分 |
| 2026-12-21 02:30 | /experiment-plan | model_files.json | implementation | 基座文件与 SHA-256 |
| 2026-12-21 02:30 | /experiment-plan | mulms-measurement-linking-zh.ipynb | implementation | 从一道题到完整评测的中文教程 |
| 2026-12-21 02:30 | /experiment-plan | pilot.json | implementation | 先导实验配置 |
| 2026-12-21 02:30 | /experiment-plan | probe.py | implementation | 仅训练与验证集的表示诊断 |
| 2026-12-21 02:30 | /experiment-plan | recipe.json | implementation | 实际训练参数 |
| 2026-12-21 02:30 | /experiment-plan | refine-logs/EXPERIMENT_PLAN.md | implementation | 评测前计划 |
| 2026-12-21 02:30 | /experiment-plan | refine-logs/EXPERIMENT_TRACKER.md | implementation | 实验状态 |
| 2026-12-21 02:30 | /experiment-plan | replay.py | implementation | 从无原文的预测序列离线复算及按句查错 |
| 2026-12-21 02:30 | /experiment-plan | replica.py | implementation | 多种子对照与稳定性 |
| 2026-12-21 02:30 | /experiment-plan | requirements-linux-py311-cu130.txt | implementation | 依赖版本与 wheel 校验值 |
| 2026-12-21 02:30 | /experiment-plan | results/all_locks.json | implementation | 正式测试前核对的输入、阈值与十六套权重记录 |
| 2026-12-21 02:30 | /experiment-plan | results/base_examples.jsonl | implementation | 基座合成例句结果 |
| 2026-12-21 02:30 | /experiment-plan | results/checks.json | implementation | 候选重排与负例抽样 |
| 2026-12-21 02:30 | /experiment-plan | results/contrast.json | implementation | 等长词交换合成诊断 |
| 2026-12-21 02:30 | /experiment-plan | results/corpus_audit.json | implementation | 数据规模与隔离统计 |
| 2026-12-21 02:30 | /experiment-plan | results/decisions.json | implementation | 按公开候选顺序保存的二值预测，不含原文和答案 |
| 2026-12-21 02:30 | /experiment-plan | results/dense_controls.json | implementation | 两种批量的输出投影对照 |
| 2026-12-21 02:30 | /experiment-plan | results/domain_comparison.json | implementation | 各领域迁移差异 |
| 2026-12-21 02:30 | /experiment-plan | results/domain_fit_runtime.json | implementation | 留领域训练占用 |
| 2026-12-21 02:30 | /experiment-plan | results/domain_frozen.json | implementation | 各折已锁定指纹 |
| 2026-12-21 02:30 | /experiment-plan | results/domain_test_runtime.json | implementation | 留领域测试占用 |
| 2026-12-21 02:30 | /experiment-plan | results/extract_runtime.json | implementation | 基座提取占用 |
| 2026-12-21 02:30 | /experiment-plan | results/fit_runtime.json | implementation | 主训练占用 |
| 2026-12-21 02:30 | /experiment-plan | results/frozen.json | implementation | 主模型已锁定指纹 |
| 2026-12-21 02:30 | /experiment-plan | results/gradient_trace.json | implementation | 一条公开训练题的临时更新和正式批次重放 |
| 2026-12-21 02:30 | /experiment-plan | results/history.json | implementation | 训练配置、验证轨迹与重载差异 |
| 2026-12-21 02:30 | /experiment-plan | results/replica_fit_runtime.json | implementation | 额外训练占用 |
| 2026-12-21 02:30 | /experiment-plan | results/replica_frozen.json | implementation | 多种子锁定记录 |
| 2026-12-21 02:30 | /experiment-plan | results/replica_test_runtime.json | implementation | 额外评测占用 |
| 2026-12-21 02:30 | /experiment-plan | results/test_audit.json | implementation | 测试端点、错误与配对差值 |
| 2026-12-21 02:30 | /experiment-plan | results/test_base.json | implementation | 百灵原始基座 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_calibrated.json | implementation | 仅用训练集调阈值 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_direct.json | implementation | 独立全前向对照 |
| 2026-12-21 02:30 | /experiment-plan | results/test_lodo.json | implementation | 百灵 LoRA 留领域 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_lodo_logit.json | implementation | 逻辑回归留领域 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_logit.json | implementation | 逻辑回归 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_nearest.json | implementation | 测试距离规则 |
| 2026-12-21 02:30 | /experiment-plan | results/test_no_competitors.json | implementation | 删除全部竞争对 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_prompt.json | implementation | 冻结的提示指纹与长度 |
| 2026-12-21 02:30 | /experiment-plan | results/test_random_drop.json | implementation | 随机删等量 · test |
| 2026-12-21 02:30 | /experiment-plan | results/test_runtime.json | implementation | 测试占用 |
| 2026-12-21 02:30 | /experiment-plan | results/test_seeds.json | implementation | 多种子汇总 |
| 2026-12-21 02:30 | /experiment-plan | results/test_source_check.json | implementation | test 原始实体编号独立复算 |
| 2026-12-21 02:30 | /experiment-plan | results/test_tuned.json | implementation | 百灵 LoRA 全量 · test |
| 2026-12-21 02:30 | /experiment-plan | results/thresholds.json | implementation | 训练集拟合的关系阈值 |
| 2026-12-21 02:30 | /experiment-plan | results/train_nearest.json | implementation | 训练距离规则 |
| 2026-12-21 02:30 | /experiment-plan | results/train_prompt.json | implementation | 冻结的提示指纹与长度 |
| 2026-12-21 02:30 | /experiment-plan | results/train_source_check.json | implementation | train 原始实体编号独立复算 |
| 2026-12-21 02:30 | /experiment-plan | results/tuned_examples.jsonl | implementation | 适配器合成例句结果 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_audit.json | implementation | 验证候选证据与路径 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_base.json | implementation | 百灵原始基座 · validation |
| 2026-12-21 02:30 | /experiment-plan | results/validation_calibrated.json | implementation | 仅用训练集调阈值 · validation |
| 2026-12-21 02:30 | /experiment-plan | results/validation_logit.json | implementation | 验证逻辑回归 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_modes.json | implementation | 选择输入方案的完整验证记录 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_nearest.json | implementation | 验证距离规则 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_no_competitors.json | implementation | 删除全部竞争对 · validation |
| 2026-12-21 02:30 | /experiment-plan | results/validation_probes.json | implementation | 末层表示线性诊断 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_prompt.json | implementation | 冻结的提示指纹与长度 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_random_drop.json | implementation | 随机删等量 · validation |
| 2026-12-21 02:30 | /experiment-plan | results/validation_source_check.json | implementation | validation 原始实体编号独立复算 |
| 2026-12-21 02:30 | /experiment-plan | results/validation_tuned.json | implementation | 百灵 LoRA 全量 · validation |
| 2026-12-21 02:30 | /experiment-plan | run.sh | implementation | 离线分步入口 |
| 2026-12-21 02:30 | /experiment-plan | scoring.py | implementation | 分数转边与阈值校准 |
| 2026-12-21 02:30 | /experiment-plan | select_prompt.py | implementation | 在验证集选择输入 |
| 2026-12-21 02:30 | /experiment-plan | tests.py | implementation | CPU 回归测试 |
| 2026-12-21 02:30 | /experiment-plan | trace_step.py | implementation | 用同一批次和单题对照理解梯度与参数更新 |
| 2026-12-21 02:30 | /experiment-plan | train.py | implementation | LoRA、困难负例与断点恢复 |
| 2026-12-21 02:30 | /experiment-plan | verify_results.py | implementation | 独立原始编号复算 |
