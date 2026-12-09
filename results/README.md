# 实证图表

结果来自 [v0.2.0-rebuild](https://github.com/VinZch/us_narrative_pricing/releases/tag/v0.2.0-rebuild) 的 CPU 实证快照。变量、样本与统计口径见[实证报告](../docs/empirical-report.md)。

| 图 | 预览 | 矢量版 | 对应结果表 |
| --- | --- | --- | --- |
| 1　研究流程与样本漏斗 | [PNG](figures/figure_1_pipeline.png) | [PDF](figures/figure_1_pipeline.pdf) | [样本漏斗](tables/sample_funnel.csv) |
| 2　叙事表征与主题 | [PNG](figures/figure_2_representation.png) | [PDF](figures/figure_2_representation.pdf) | [表征对照](tables/representation_comparison.csv) · [主题时序](tables/topic_quarters.csv) · [原子诊断](tables/narrative_atoms.csv) |
| 3　同群扩散 | [PNG](figures/figure_3_diffusion.png) | [PDF](figures/figure_3_diffusion.pdf) | [网络对照](tables/network_comparison.csv) · [阶段参数](tables/hawkes_parameters.csv) |
| 4　样本外文本定价 | [PNG](figures/figure_4_text_pricing.png) | [PDF](figures/figure_4_text_pricing.pdf) | [增量 R²](tables/forward_text_gain.csv) · [五分位](tables/text_quintiles.csv) · [场域差值](tables/text_prepared_qa.csv) |
| 5　动态事件响应 | [PNG](figures/figure_5_dynamic.png) | [PDF](figures/figure_5_dynamic.pdf) | [逐日估计](tables/dynamic_response.csv) |
| 6　六类模型 | [PNG](figures/figure_6_estimators.png) | [PDF](figures/figure_6_estimators.pdf) | [模型矩阵](tables/model_matrix.csv) |
| 7　森林异质性 | [PNG](figures/figure_7_heterogeneity.png) | [PDF](figures/figure_7_heterogeneity.pdf) | [BLP/GATES](tables/blp_gates.csv) · [CLAN](tables/clan.csv) · [TreeSHAP](tables/treeshap.csv) |
| 8　稳健性与证伪 | [PNG](figures/figure_8_robustness.png) | [PDF](figures/figure_8_robustness.pdf) | [稳健性矩阵](tables/robustness_matrix.csv) · [置换](tables/peer_quarter_permutation.csv) · [发布日期](tables/chatgpt_repricing.csv) |

[全部 CSV](tables/) · [原始运行指纹](cpu_manifest.json) · [分阶段复算](audit/replay_compare.log) · [结构和哈希复验](audit/checksum_verify.log) · [制图验收](audit/final_checks.json)
