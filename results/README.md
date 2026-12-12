# 课程版结果

以下对应 2026 年 12 月 12 日课程版。[正文](../docs/research-report.docx)说明样本、单位和结论。

| 分析 | 主表 | 图 |
| --- | --- | --- |
| 样本覆盖 | [分支及支持量](tables/sample_branches.csv) | [样本分支](figures/01_sample_branches.png) |
| 词典与稀疏语义 | [角色测量](tables/measurement_by_role.csv) · [企业内相关](tables/indicator_correlations.csv) · [人工支持](tables/human_support.csv) | [原子](figures/02_atoms.png) · [企业间与企业内](figures/03_measurement.png) |
| 概率与强度 | [三状态](tables/state_rates.csv) · [形成对照](tables/formation_contrasts.csv) · [强度](tables/strength_metrics.csv) | [状态时序](figures/04_state.png) · [校准及误差](figures/05_calibration.png) |
| 同群增量 | [真实图消融](tables/peer_ablation.csv) · [两套随机图](tables/network_placebo_summary.csv) | [结构诊断](figures/06_network.png) |
| 市场反应 | [条件关联](tables/pricing_associations.csv) · [预测增量](tables/pricing_contrasts.csv) · [旧口径桥接](tables/pricing_bridge.csv) | [三窗系数](figures/07_market.png) · [逐周影响](figures/08_weekly.png) |

[形成事件预测](state_predictions.parquet) · [三窗事件预测](market_predictions.parquet) · [时间折核对](market_split_audit.parquet) · [研究卡](research_card.json) · [正式程序检查](validation.json)

结果表中标为旧 M5、Hawkes 或森林的行服务于正文的口径对照与失败诊断。
