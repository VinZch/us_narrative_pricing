# 美股财报电话会叙事形成、扩散与异质性定价

基于 2021 年至 2025 年 5 月的美股财报电话会，研究 AI 叙事如何形成、如何在业务同群间同步，以及它与即时和会后异常收益的关系。流水线从原始转录出发，提取 BGE / FinBERT 特征，再构造稀疏叙事、滚动同群网络和事件定价面板。

[实证报告](docs/empirical-report.md) · [复现指南](docs/reproduction.md) · [图表索引](results/README.md) · [CPU 结果 Release](https://github.com/VinZch/us_narrative_pricing/releases/tag/v0.2.0-rebuild)

## 当前结果

| 问题 | 主要结果 | 结果表 |
| --- | --- | --- |
| 文本是否包含即时收益信息？ | 3,279 场电话会的滚动样本外预测中，B5 将即时 CAR 的 R² 从 1.19% 提至 1.91%。可同时构造财务 SUE 的 1,366 场子样本中，文本高低组即时价差为 +1.04 个百分点（p=0.111）。 | [预测](results/tables/forward_text_gain.csv) · [五分位](results/tables/text_quintiles.csv) |
| 文本同群能否捕捉叙事同步？ | 滞后叙事热度的样本外 R² 为 0.578，行业分组为 0.347。30 日 Hawkes 分支比从发布前的 0.716 降至发布后 Boom 期的 0.667。 | [同群对照](results/tables/network_comparison.csv) · [Hawkes](results/tables/hawkes_parameters.csv) |
| 叙事是否伴随定价与漂移？ | 6,622 场共同样本中，M5 的 AI 叙事创新系数对应即时 CAR **+0.322 个百分点**（95% CI [0.129, 0.514]，Holm p=0.011）。三个处理变量的 20 日与 60 日 BHAR 区间均跨零。留出森林的即时 AI 异质性排序反向，60 日排序未得到支持。 | [模型矩阵](results/tables/model_matrix.csv) · [留出检验](results/tables/blp_gates.csv) |

即时结果是控制协变量后的事件层关联。样本包含大型股，历史成分股身份、转录实际到达时点与可交易净收益仍待验证。样本从 9,350 场原始电话会筛至 9,210 场 GPU 交接、8,548 场市场面板和 6,622 场定价共同样本。[样本漏斗](results/tables/sample_funnel.csv)

## 复核

克隆后用 Python 3.11 直接核对已发布的表图和源码指纹。

```bash
git clone https://github.com/VinZch/us_narrative_pricing.git
cd us_narrative_pricing
python3.11 scripts/verify_snapshot.py
```

八阶段 CPU 重建、GPU 交接下载、数据来源与快照核验命令见[复现指南](docs/reproduction.md)。

- [`src/`](src/) 包含语料处理、GPU 特征、市场对齐、表征、扩散、面板、定价和稳健性脚本。
- [`results/`](results/) 收录 25 张 CSV、8 张 PDF/PNG 图及关键验收记录。
- [`docs/archive/`](docs/archive/) 收录初始方案、GPU 阶段评审和重构设计。
