# Abalone-v3 一键实验

实验已完成；逐轮增益、每折选择和最终模型说明见 [Abalone 结构优化记录](ABALONE-RRL-OPTIMIZATION-PLAN.md#abalone-v3-执行结果五条支路从同一个-a0-出发)。

在 `Proj/` 目录启动、查询或续跑：

```bash
.venv/bin/python experiments/abalone_v3.py start
.venv/bin/python experiments/abalone_v3.py status
tail -f results/abalone/v3/runner.log
```

`start` 在后台运行；电脑重启或训练中断后，再运行同一条 `start` 即可继续。已完成任务会核对配置、预测、规则和模型文件的哈希后复用；未完成任务按原划分与种子重训。单任务最多运行一小时，默认最多尝试三次。默认并行数按 CPU、内存取上限 6；可用 `--workers 4` 调低。**本脚本不会自动提交或推送 Git。**

实验从固定的纯规则 `20@64` 参照出发，独立比较切点位置、切点数量、逻辑层宽度、连接上限、逻辑深度。每个外层训练集内部用三折、两个种子筛选，再将有内层证据的因素组成有限网格；固定的“分位数／树切点 × 无限制／cap 8”对照始终保留。原有 Huber 训练、训练内早停和仅根据规则激活拟合的 Ridge 输出头保持不变。五个外层测试折只评价选定流程；全数据另作内部选择并训练一个最终模型。主指标为 RMSE，同时保留 MAE、R²、高 Rings 误差、规则连接数和支持度相关诊断。

`results/abalone/v3/` 中的 `design.json` 锁定候选、数据与源码哈希，`splits.json` 保存索引；`jobs/<任务 ID>/` 保存每次训练的任务、日志、原始预测、规则 JSON/Markdown、指标，以及外层或全数据模型。最终汇总表、外层逐样本预测和 `final_model.pth`／`final_rules.json`／`final_rules.md` 单独放在结果目录顶层，便于 Git 跟踪。数量巨大的 `jobs/` 留在本机并由 `.gitignore` 排除；删除它会失去逐任务复盘和断点续跑能力。全数据最终模型没有独立测试分数。
