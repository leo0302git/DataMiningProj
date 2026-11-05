# DIA-v3 一键实验

在 `Proj/` 目录运行：

```bash
.venv/bin/python experiments/dia_v3.py start
```

命令会在后台启动实验，默认并行数按本机 CPU、内存自动决定（当前 Mac 为 6 个训练进程，每个进程使用 2 个 PyTorch 线程）。查询进度、查看日志：

```bash
.venv/bin/python experiments/dia_v3.py status
tail -f results/dia/v3/runner.log
```

进程中断或电脑重启后，再运行相同的 `start` 命令即可继续。已完成的单次训练直接复用；正在训练的任务会按原配置、数据划分和随机种子重跑。每个任务首次失败后最多自动重试两次，单次超过 1 小时也按失败重试；失败日志留在该任务目录的 `attempt_*.log`。默认同时运行 6 个任务，可用 `--workers 4` 调低；`--max-attempts 3` 表示每次启动期间单个任务最多尝试三次。运行状态由文件锁判断，旧 PID 不会阻止重启。

实验依次执行：DIA0 与五路单因素实验的训练内比较 → 按训练内证据确定每折联合网格 → 联合搜索 → 外层五折评价 → 全数据模型。五路实验共用同一个 `5@32` 强对照，彼此不继承选择结果；联合搜索才组合有用的结构。旧实验的强对照成绩可用于核对，v3 会重新训练 DIA0，以便留下统一格式的逐样本 logits、概率、规则和模型文件。外层测试折的结果不会用于决定网格。

`results/dia/v3/` 中的 `design.json` 锁定数据与源码哈希、候选范围和训练配方；`splits.json` 保存每折样本索引；`jobs/<任务 ID>/task.json` 是输入，`result.json` 是完成标记，并校验预测、规则与模型文件的哈希和预测行数。每个任务保存逐样本 `predictions.csv`（原始标签、预测类别、两类 logits、硬逻辑 logits 和按学习后温度计算的阳性概率）、`rules.txt`、完整指标及重试日志；外层与全数据任务还保存 `model.pth`，写盘后会重载核对硬逻辑输出。`all_jobs.csv` 索引全部已完成任务及其原始预测；`screen_inner.csv`、`joint_inner.csv`、`outer_metrics.csv`、`paired_deltas.csv`、`summary.csv` 和选择记录用于追踪每一步。原始 DIA 文件保留在 `data/raw/dia/`，设计文件记录了实际使用数据的哈希。

逐任务的 `jobs/` 数量很大，保留在本机供续训和审计，Git 追踪顶层汇总、汇集的 `outer_predictions.csv` 与单独导出的 `final_model.pth`、`final_rules.txt`。清理本机 `jobs/` 会失去逐任务复盘和断点续跑能力。

运行期间若修改 RRL 或本脚本的源码，当前实验会停下，避免不同版本混入同一结果目录。需要换实验设计时使用新的 `--output` 目录。全数据模型只保存训练内选择和模型文件，不赋予独立测试分数。
