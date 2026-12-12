# 企业何时会在财报电话会上谈论 AI？

基于 2021 年至 2025 年 5 月美股财报电话会的叙事测量、会前预测与市场反应研究。这里是 2026 年 12 月 12 日课程版的公开参考仓库。

[研究报告](docs/research-report.docx) · [表图索引](results/README.md) · [复现说明](docs/reproduction.md) · [运行视频和发布说明](https://github.com/VinZch/us_narrative_pricing/releases/latest)

| 问题 | 同样本证据 |
| --- | --- |
| 多看几场披露有帮助吗？ | 4,858 场探索性滚动回测中，三状态比两状态的 Brier 低 0.00866，十个季度均有改善。 |
| 同群让预测更好吗？ | 真实同群在行业和市场历史之外的 Brier 改善为 0.00086，95% 区间 [−0.00082, 0.00254]。两种结构随机图对照各 199 次。 |
| 市场怎样反应？ | 2,762 场共同市场样本中，出现惊喜每增加一个标准差，CAR[0,+1] 的条件关联为 −0.003 个收益百分点，95% 区间 [−0.287, 0.281]。 |

主目标是冻结窄词典对准备稿中 AI 表述的命中，稀疏语义分数提供原文回读线索。独立人工盲审仍待组员回填。识别窗口、连续强度、收益预测及旧 M5 的同口径对照见研究报告。

## 从公开数据复算

在仓库根目录使用 Python 3.11。

```sh
python scripts/verify_snapshot.py
python -m pip install -r requirements-demo.txt
python scripts/course_demo.py --data results --output outputs/public-demo
```

复算从逐事件留出预测生成 Brier 表，从结果表重绘八图，并核对同一场事件的状态、窄词典命中和出现惊喜。完整模型重拟合需原工程的冻结输入，公开复算范围及输入路径见[复现说明](docs/reproduction.md)。
