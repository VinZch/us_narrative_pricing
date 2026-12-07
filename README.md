# 美股财报电话会 GPU 文本特征

本项目交付方案中的 GPU 阶段及其文本输入准备。`01_fetch_data.py` 整理电话会语料，`02_align_and_embed.py` 对齐 NYSE 交易日、拆分陈述与问答，并在本机运行 BGE 和 FinBERT。`verify_gpu_outputs.py` 可在 CPU 上校验交接文件。

## 下载已完成的 GPU 结果

从 GitHub Release 下载 `gpu-results.zip` 和 `transcripts-raw.zip`，在克隆后的项目根目录解压。前者包含 9,210 场的全量特征、200 场验证样本、块级向量及运行日志，后者包含清洗前的 9,350 场电话会 Parquet 输入表。文件会落入脚本默认使用的 `data/` 和 `logs/` 目录。 [GPU 结果发布页](https://github.com/VinZch/us_narrative_pricing/releases/tag/v0.1.0-gpu)

## 在 Windows 上复现

在项目目录打开 PowerShell。本机已配置 `.venv`，首次在另一台 Windows 电脑部署时按以下步骤安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
# 国内连接 Hugging Face 较慢时可启用镜像
$env:HF_ENDPOINT = 'https://hf-mirror.com'
.\.venv\Scripts\python.exe src/01_fetch_data.py
.\.venv\Scripts\python.exe -u src/02_align_and_embed.py --sample 200 --device cuda
.\.venv\Scripts\python.exe src/verify_gpu_outputs.py data/interim/sample_200
.\.venv\Scripts\python.exe -u src/02_align_and_embed.py --full --device cuda
.\.venv\Scripts\python.exe src/verify_gpu_outputs.py
```

`--device auto` 会按 CUDA、MPS、CPU 的顺序选择设备。Windows 运行使用 CUDA 12.6 版 PyTorch、FP16 和默认 64 块批次。每 128 场写入一次检查点，原参数重跑可接续已完成的块。`--sample` 的结果写至单独子目录。

## 数据和特征口径

- 按电话会日历日期筛选 2021–2025 年，另保留公司财年和财季。输入采用同一 Kurry/Bose345 文本语料的角色标注版本，按角色和分段保留管理层陈述及整段 Q&A（含回答，去除主持人），排除源数据确认的错配公司、少于 300 词的原文和缺少可验证问答的记录。源语料也收录大型股，历史 S&P 500 成分股身份需要独立的时点成员数据验证。[语料字段与标注说明](https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns)
- 上游语料覆盖至 2025-05-15，行业列是语料作者从 Yahoo Finance 取得的现行分类。`gpu_run.json` 记录实际纳入的年份和季度样本量以及筛选计数。盘前与盘后回报对齐需要另行验证电话会时间的时区。本项目保留原始时间字符串，日期落在非交易日时顺延至下一交易日。[原始语料](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts)
- 对管理层陈述与 Q&A 分别切 384 token 的滑动块（含两个特殊 token，重叠 32 token）。BGE 对块取归一化的 CLS 向量，按场按部分对块等权平均。`*_max_ai_similarity` 为同一部分内所有块与三个 AI 原型的最大余弦相似度，原型句保存在运行清单里。[BGE 模型](https://huggingface.co/BAAI/bge-base-en-v1.5)
- FinBERT 对管理层陈述的各块计算正面、负面、中性概率，整场等权平均后计算 `P_pos - P_neg`。[FinBERT 模型](https://huggingface.co/ProsusAI/finbert)

## 交接文件

| 文件（`data/interim/`） | 内容 |
| --- | --- |
| `embeddings_bge.npz` | `event_id`、`mgmt` 和 `qa` 两组 768 维向量、两组最大 AI 原型相似度及各自的块数 |
| `sentiment_finbert.parquet` | `event_id`、三类概率、`net_sentiment` 及管理层文本的块数 |
| `aligned_events.parquet` | `event_id`、代码、日历期间、财务期间、电话会日期、交易日、来源公司信息 |
| `transcript_sections.parquet` | 按 `event_id` 对齐的 `mgmt_text` 和 `qa_text`，可用于关键词基线和因子解释 |
| `chunks/` | 按 `gpu_run.json` 列出的块级向量。块索引 `chunk_section_index // 2` 为当前文件内事件的行号，余数 0/1 分别为陈述和 Q&A。`chunk_start_token` 和 `chunk_end_token` 为该部分正文的 BGE token 区间，右端不含。 |
| `gpu_run.json` | 实际调用数、数据覆盖、模型版本、运行设备、参数、块文件清单 |

用 `event_id` 连接各文件。稀疏分解、SEC 财务与日行情对齐、收益窗口和因果建模属于后续 CPU 分析。
