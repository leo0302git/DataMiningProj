# DM

2026 年秋季数据挖掘课程大作业：在两个表格数据集上比较可解释模型与基线模型。

成员阅读入口：[大作业简介](docs/GROUP-BRIEF.md)；需要查看逐轮实验和指标时，再读[大作业协作总览](docs/ONEPAGE.md)。

最终报告见 `output/pdf/DM-course-report.pdf`；实验代码位于 `experiments/`。

## 项目范围

- DIA：使用 RDKit 数值描述符进行二分类；`SMILES` 仅作为标识，不参与建模。
- Abalone：以 `Rings` 为回归目标。
- 模型：RRL、线性模型、树集成模型与手写广义线性模型。

## 目录说明

- `data/raw/`：纳入 Git 的 UCI 官方原始数据；体积合理的处理后数据也默认追踪。
- `analysis/`：可复现的数据分析与作图脚本。
- `results/eda/`：纳入 Git 的 EDA 统计表与精选图片。
- `models/rrl/`：固定版本的上游 RRL 副本，来源见其中的 `UPSTREAM.md`。
- `models/tree_ensemble/`、`models/manual_glm/`：独立对比模型。
- `download_data.py`：下载并校验课程所需的官方原始数据。

## 初始化

```bash
uv sync
uv run python download_data.py
uv run python models/rrl/prepare_dia.py
uv run python models/rrl/prepare_abalone.py
uv run pytest -q
```

上述命令会校验或下载官方数据、制备 RRL 输入并验证代码。课程提交包包含原始数据和文档，不含体积较大的逐任务训练缓存；包内保留两任务重复五折实验的 `design.json` 和 `splits.json`。Git 仓库另保存实验汇总、预测、规则与最终模型。

## 复现优化实验

从单因素实验到二维网格实验，按下面的顺序在项目根目录运行；`--output` 将新记录写到仓库外，保留已归档的结果。实验量较大，可按机器资源调整 `--workers`，中断后原命令可续跑。

```bash
uv run python experiments/dia_v3.py run --output ../tmp/reproduce/dia-v3 --workers 4
uv run python experiments/dia_v4.py run --output ../tmp/reproduce/dia-v4 --workers 4
uv run python experiments/abalone_v3.py run --output ../tmp/reproduce/abalone-v3 --workers 4
uv run python experiments/abalone_v4.py run --output ../tmp/reproduce/abalone-v4 --workers 4
```

两轮的固定配置、数据划分、逐折预测和模型选择结果见 `results/dia/` 与 `results/abalone/`；实验动机与结论见 `docs/DIA-RRL-OPTIMIZATION-PLAN.md`、`docs/ABALONE-RRL-OPTIMIZATION-PLAN.md` 和最终报告。
