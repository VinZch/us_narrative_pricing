# 课程版复现

## 公开快照

运行 `python scripts/verify_snapshot.py` 核对发布文件及源码。验证只需要 Python 3.11 标准库。安装 `requirements-demo.txt` 后运行 `python scripts/course_demo.py --data results --output outputs/public-demo`。可从逐事件留出概率独立重算 Brier 并与报告用表对照。制图重用冻结统计表，输出包括八张图、Brier 表和可定位原文的研究卡。

公开结果包含逐事件的出现、强度与市场窗口预测，以及样本键、模型对照、标签时间线和统计汇总。原子和同公司案例保留事件 ID、话语场域、可用 token 范围和分数。研究卡保留报告引用的短句。全文、逐条盲审底稿、行情和 GPU 文件由原工程管理。

## 完整重拟合

完整运行使用 Python 3.11、`requirements-course.txt` 及原始工程中冻结的 `data/` 与 `outputs/`。将当前代码放到拥有这些输入的项目根目录。新建输出目录，运行

```sh
python -m pip install -r requirements-course.txt
PYTHONPATH=src python -m experiments.course_final --output outputs/course-replay
```

| 冻结位置 | 用途 |
| --- | --- |
| `data/interim` 和 `data/cache/bge-tokenizer` | GPU 清单、BGE 块、对齐转录和 tokenizer |
| `outputs/rebuild` | 六因子调节市场面板、同群边、SAE 参数和 M5 残差 |
| `outputs/semantic-diagnostics` | 句级候选和角色测量 |
| `outputs/measurement-pricing` | 先导形成预测与对照结果，其原始清单用于检验输入一致性 |
| `outputs/annotation-review` 与 `outputs/qa-subquestions` | 用唯一 ID 跟踪人工标签的原工作表及冻结边界 |

公开快照的 [provenance.json](../results/provenance.json) 记录分析原始输入的路径和 SHA-256。其公开文件指纹另列在 [SHA256SUMS.json](../results/SHA256SUMS.json)。对照分析结果时，公开脱敏表和私有原表使用各自的指纹。

上游的行情和因子可能有修订。股票和股本处理源自冻结 Yahoo 行情及 SEC 申报。因子为 French FF5 加动量。转录和分块模型的来源见下。全量重新下载不能保证复刻原始输入字节。具备上游数据的读者可通过 `src/01_fetch_data.py`、`src/02_align_and_embed.py` 与 `run_rebuild.sh` 重建上游，之后用 `experiments.semantic_diagnostics` 生成语义候选，并以 `experiments.measurement_pricing` 重拟合对照批次。

- [财报转录语料](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts)
- [角色标注语料](https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns)
- [BGE 模型](https://huggingface.co/BAAI/bge-base-en-v1.5)
- [French 因子库](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- [SEC EDGAR 接口](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

## 独立人审

配套代码 `scripts/evaluate_course_review.py` 读取冻结开发集、A/B 的独立回填和按 review_id 匹配的裁决文件。它会输出一致率、κ、探针结果和发行人重抽区间。新问答的回填入口为 `experiments.qa_subquestion_validation`，以 subquestion_id 对齐。没有可判人工参考时，研究报告只使用窄词典命中这个主目标。
