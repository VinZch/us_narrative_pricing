# 复现指南

## 查看和验证公开结果

安装 Python 3.11 后，在仓库根目录运行以下命令。验证源码、25 张 CSV 和 8 张双格式图时只使用 Python 标准库。

```bash
python3.11 scripts/verify_snapshot.py
```

从 [v0.2.0-rebuild](https://github.com/VinZch/us_narrative_pricing/releases/tag/v0.2.0-rebuild) 下载下列资产。下载到同一目录时，在该目录运行 `shasum -a 256 -c SHA256SUMS` 校验两个 ZIP 的完整性。Windows 可用 `Get-FileHash -Algorithm SHA256` 对照清单。

| 文件 | 内容和用法 |
| --- | --- |
| `rebuild-results.zip` | 表图、派生研究数据、原始运行清单和验证日志。解压到单独的审阅目录（例如 `review/`）。使用 `python3.11 scripts/verify_snapshot.py --archive downloads/rebuild-results.zip` 复验内部清单。 |
| `rebuild-sec-inputs.zip` | 518 份 CPU 面板用的 SEC Company Facts 快照和 1 张发行人映射。解压到克隆后的根目录，保留 `data/` 层级。 |
| `SHA256SUMS` | 两个发布归档的 SHA-256。 |

结果包保留 51 项原始产物的字节，并为另外三项提供公开版。两个事件面板的公开版移除了 `market_price` 和 `daily_volumes`，原子证据表的公开版保留 `event_id`、场域和 token 范围，移除了重刊的转录正文。公开版文件名以 `.public.parquet` 结尾，使用独立的 `public_manifest.json` 对照。模型结果、统计表和图从原始快照直接提取。

## 从 GPU 交接开始重建

在全新克隆中使用 Python 3.11。下载 [GPU 阶段 Release](https://github.com/VinZch/us_narrative_pricing/releases/tag/v0.1.0-gpu) 的两个归档，然后解压到仓库根目录。

| GPU 归档 | 作用 | SHA-256 |
| --- | --- | --- |
| `gpu-results.zip` | 9,210 场全量交接、200 场样本、BGE 块向量与 FinBERT | `6d07115998e12b546281bd33bda453dc60c98f93de12a59d248db281ec873827` |
| `transcripts-raw.zip` | 9,350 场原始角色级转录，供词典和问答特征使用 | `640ca36527cb6fc3c6ed7dc5d4aecb9b93ee6fecffe23842c364b6ea711eb638` |

```bash
python3.11 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install -r requirements-cpu.txt
.venv-cpu/bin/python -m zipfile -e downloads/gpu-results.zip .
.venv-cpu/bin/python -m zipfile -e downloads/transcripts-raw.zip .
.venv-cpu/bin/python -m zipfile -e downloads/rebuild-sec-inputs.zip .
.venv-cpu/bin/python src/verify_gpu_outputs.py data/interim
.venv-cpu/bin/python src/03_fetch_market.py --only prices
./run_rebuild.sh --output outputs/online-rebuild
```

在线重建会读取价格和 SEC 缓存，并在缺失时下载 FF3、FF5、Momentum、词典及 tokenizer。若从当期 SEC 数据重建，可改为运行 `SEC_USER_AGENT='姓名 有效联系邮箱' .venv-cpu/bin/python src/03_fetch_market.py --only sec` 来生成发行人映射与申报缓存。

Windows PowerShell 可用 `py -3.11 -m venv .venv-cpu` 创建环境，将上述 Python 路径替换为 `.\.venv-cpu\Scripts\python.exe`。运行入口替换为 `.\.venv-cpu\Scripts\python.exe -u src/verify_rebuild_outputs.py --output outputs/online-rebuild`。重新下载 SEC 数据时用 `$env:SEC_USER_AGENT` 设置联系信息。

市场、因子及财务文件以本地下载的版本为准。上游行情的覆盖、公司行动、历史因子和 SEC 内容会更新，重新下载后的文件和结果可能与发布版不同。Yahoo 原始行情、French 因子及 LM 词典从各自来源取得。项目发布现有 GPU 交接、SEC 快照、研究派生产物及原始清单。[Yahoo 服务条款](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html?.intl=us&.lang=en-US) · [French 因子库](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [LM 词典学术用途](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) · [SEC 数据复用说明](https://www.sec.gov/about/webmaster-frequently-asked-questions)

## 使用原始冻结输入离线复算

使用 [运行清单](../results/cpu_manifest.json) 的 `inputs` 字段对照全部 605 个输入的路径、大小、SHA-256。源快照包含 GPU 两个归档和 SEC 快照，还需要原始版本的 `data/market/prices.parquet`、三份因子 ZIP 和生成的两份因子 Parquet、词典与 tokenizer。精确离线重算需要本地保留这些冻结输入。

- `data/cache/bge-tokenizer/tokenizer.json` 使用 GPU 运行清单里的 BGE revision。[固定版本 tokenizer](https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/tokenizer.json)
- `data/cache/market/loughran_mcdonald.csv` 的冻结散列可与 1993–2021 镜像版本核对。[固定版本词典](https://raw.githubusercontent.com/Microkiller/Dic/f632207db75f94414dceb86c6aa78ce33e0cf041/Loughran-McDonald_MasterDictionary_1993-2021.csv)
- 冻结的行情与因子输入必须与清单对应。发布时核对发现，当前 FF3 与冻结版在研究行情窗口内有 1,223 / 1,444 个交易日的原始因子或无风险利率字段不同。在线下载所得版本用于独立复算。

```bash
./run_rebuild.sh --offline --output outputs/offline-replay
./run_rebuild.sh --verify --output outputs/offline-replay
```

`--verify` 对指定运行目录及本地输入执行结构、公式和 SHA-256 检查。它校验该目录自己的 `cpu_manifest.json`。将独立运行与发布结果对照时，应比较两份清单和关键结果表。原始本地端到端离线运行约 19 分钟，另有一次分阶段复算对照。[复算对照](../results/audit/replay_compare.log)

## 从原始转录提取 GPU 特征

以下以 Windows PowerShell 为例。原运行使用 Python 3.11、CUDA 12.6、FP16、64 块批次，并为完整运行保存可续跑的块检查点。可从 GPU Release 解压原始转录，也可运行第一条脚本从锁定的角色标注语料修订下载。原模型 revision 记录在 `data/interim/gpu_run.json`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/01_fetch_data.py
.\.venv\Scripts\python.exe -u src/02_align_and_embed.py --sample 200 --device cuda
.\.venv\Scripts\python.exe src/verify_gpu_outputs.py data/interim/sample_200
.\.venv\Scripts\python.exe -u src/02_align_and_embed.py --full --device cuda
.\.venv\Scripts\python.exe src/verify_gpu_outputs.py data/interim
```

`--device auto` 依次尝试 CUDA、MPS 和 CPU。GPU 交接按 `event_id` 串起 `aligned_events.parquet`、`embeddings_bge.npz`、`sentiment_finbert.parquet`、`transcript_sections.parquet` 与块分片。分片中的 `chunk_section_index // 2` 是该文件内事件行号，余数 0 表示准备稿、1 表示问答。token 边界为左闭右开。BGE 处理 384 token 块（含特殊 token），32 token 重叠，按场及场域汇聚归一化 CLS 向量。FinBERT 用准备稿各块平均的正负概率差衡量情绪。[原始语料说明](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts) · [角色标注语料](https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns) · [BGE](https://huggingface.co/BAAI/bge-base-en-v1.5) · [FinBERT](https://huggingface.co/ProsusAI/finbert)

## 运行顺序

| 阶段 | 入口 | 产物 |
| --- | --- | --- |
| GPU 输入校验 | `src/verify_gpu_outputs.py` | 文档向量、FinBERT 和块分片结构 |
| 市场和因子 | `src/03_fetch_market.py` | 日行情、SEC 控制与 FF3、FF5 + Momentum |
| 叙事形成 | `src/04_sparse_narrative_sae.py` | B1–B5、九组 SAE 网格、双场域特征和原子诊断 |
| 定价面板准备 | `src/06_build_panel.py --prepare-only` | 事件日、财务控制、CAR、BHAR 与动态路径 |
| 同群扩散 | `src/05_network_diffusion.py` | 同群图、主题超图、Hawkes 与先锋/跟风分解 |
| 面板合成 | `src/06_build_panel.py --assemble-only` | 形成—扩散—定价共同面板 |
| 定价模型 | `src/07_causal_models.py` | 六类估计量、双向聚类、BLP/GATES/CLAN、TreeSHAP |
| 稳健性与制图 | `src/08_robustness_plots.py` | 滚动文本预测、分组定价、证伪、置换与 8 张图 |

运行入口从暂存目录校验完整结果后写入 `outputs/`，各阶段日志存入 `logs/rebuild/`。
