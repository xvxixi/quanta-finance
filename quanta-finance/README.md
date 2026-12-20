# QUANTA 宽塔财经 · 全球实时行情与 A 股场外情报终端

前后端分离架构的金融行情与 A 股场外非结构化信息采集分析系统，基于 **FastAPI (Python)** + **SQLite** 构建后端，接入 5 类真实 A 股场外数据源并实现多级清洗去重、相关性/热度排序、实时热点检索及后台定时自动抓取。

## DeepSeek 强制研判版

本版基于 xvxixi/quanta-finance 的 `87174fc7`。原版报告和指标文件移至 `archive/pre_deepseek_only/`，仅供追溯旧版运行情况。新程序不会读取它们。旧版 12 月 18 日样例中的 36 项评分均为 `local_rule`，仅能确认这份报告未采用模型评分，无法从样例推断网关是否曾收到请求。

### 启动与验收

1. 在能访问北邮人人有算力网关的**后端主机**上进入含 `run_analysis.py` 的项目目录。保留原有 `.env`，首次配置才运行 `cp -n .env.example .env`。填写 `BUPT_API_KEY`，按校内平台实际信息核对 `BUPT_LLM_BASE_URL` 和 `BUPT_LLM_MODEL`。环境变量优先，修改后重启后端。不要把密钥提交到 Git。
2. 安装依赖后选择网页或命令行运行。两者各自会发起研判，验证一次只需选择一种。网页启动命令为 `python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`。打开网页即会自动分析默认股票。命令行示例如下。

```bash
python3 -m pip install -r requirements.txt
python3 run_analysis.py --code 300750.SZ --lookback 14 --refresh
```

3. 命令行成功后在 `outputs/` 查看新生成的 Markdown 与 JSON。网页可直接导出本次成功结果。JSON 的 `llm_meta.stages` 应包含 `news_quantization` 和 `two_round_debate`，每条 `off_market.events[].scored_by` 都应为 `llm:<模型名>`。使用 `llm_meta.stage_details` 中的请求编号、返回模型名、时间和 `data/llm_usage_log.jsonl` 对照平台记录。网关未完整提供用量时显示未知，最终扣量以平台为准。
4. 断网、未配置密钥、限流、请求超时、模型不匹配、漏评或裁决不完整均会停止研判。网页清除旧结论并禁用导出，命令行以非零状态退出且不写报告。历史输出保留在磁盘，判断一次运行是否成功请核对退出状态和生成时间。单次失败也可能已有部分请求消耗 Token。
### 网页研判与用量

- 网页通过 `POST /api/analysis-jobs/{symbol}` 发起任务，通过 `GET /api/analysis-jobs/{job_id}` 查询进度。首页、切换股票或改变参数会发起查询。同一服务进程内，相同股票、基准日、窗口、控制参数和模型配置的并发请求共用一个任务。
- 成功结果在当前进程内最多复用 10 分钟。默认最新收盘模式会在跨日或跨过 15 点时重新计算。缓存命中显示原生成时间和本次 0 tokens，历史用量保留在原报告与日志里。行情刷新和研判生成时间可能不同。需要更新时点击“重新研判”，若同一任务仍在运行则继续等待。
- 计算期间可能先预览最近一次的结果。默认基准日还可预览过去 24 小时内生成、参数匹配且通过校验的命令行报告。页面会标出上次结果和生成时间。新一轮失败后清除预览，并停止导出。
- 一次全新分析最多选择 40 条资讯，每批最多 10 条，网页可并行处理两批。随后由模型做综合研判。正常流程调用 2 至 5 次。设置 `QUANTA_RETRY_CITATIONS=1` 后，如果缺少证据引用，允许额外请求一次综合研判。评分阶段和综合阶段单次输出上限分别为 4096 和 8192 tokens。
- 页面导出当前成功结果不会再调用模型。命令行和直接请求 `/api/fusion/{symbol}` 或其 `/report` 接口均独立执行。网页任务保存在内存中，使用一个 Uvicorn 工作进程，重启会清空任务。模型请求上限默认为每进程每分钟 20 次。

### 课程服务器部署

在 Linux 服务器的 `~/apps/quanta-deepseek/quanta-finance` 目录配置依赖和 `.env` 后，执行 `bash scripts/QUANTA_Open_Web.sh open` 可开启免登录访问。使用 `bash scripts/QUANTA_Open_Web.sh local` 恢复仅本机访问。脚本使用课程分配的端口 21782，启动前运行离线测试并检查进程身份。开放模式限制访客配置定时任务及直接调用批量采集接口。访客仍可触发付费研判，费用由服务端配置的账号承担。服务器重启后需重新启动服务。`scripts/restart_web.sh` 仅用于本机监听模式。

### 分工与限制

DeepSeek 逐条提取事件类型、方向、情绪分、影响强度、置信度和半衰期。程序检查所有入选编号恰好评分一次，随后用模型分数与同期行情计算时间衰减、历史路径、CSI 等数值。DeepSeek 再读取所有入选证据摘要及统计量，生成技术解读、多空双方论据、反驳、风险条件、方向等级和综合结论。文本引用编号会检查是否存在，仍须自行核对原文与推论是否相符。CSI 是公式计算值，模型判断可与数值趋势不同。行情、新闻抓取、相关性筛选、时间对齐、指标计算和图表排版仍由程序负责。控制参数 λ 为 0 只影响对照实验，两个模型阶段仍为必需。

API 参数 `use_llm=false` 返回 HTTP 400。已有前端也需要同步更新。数据不足时不会调用模型生成空白或中性报告。旧版本提供的行情摘要标签改为 MA5、MA20、MACD 和 RSI 数值。时间窗口和数据源仍受原有采集频率及可用性限制。

### 离线回归测试

在 Python 3.11 及以上版本运行 `python3 -m unittest discover -s tests -v`。测试替换外部数据与网关响应，验证模型结果影响 CSI、各阶段失败时拒绝出报告和用量记录。现场调用成功与否须通过校内平台核实。

## 项目结构

```text
quanta-finance/
├── backend/
│   ├── main.py              # FastAPI 主服务（行情 + 场外情报 API + 后台定时调度器）
│   ├── fusion_engine.py     # DeepSeek 评分、证据校验与综合研判
│   ├── web_jobs.py          # 网页任务、进度与成功结果复用
│   ├── intel_fetcher.py     # 多源 A 股场外数据并发抓取、清洗、去重与相关性/热度评分引擎
│   ├── intel_store.py       # SQLite 结构化存储、增量去重入库与抓取日志审计
│   └── requirements.txt     # Python 依赖
├── frontend/
│   └── index.html           # 响应式暗黑极简金融终端 UI（含场外舆情、7×24热点、定时任务管理）
├── scripts/                 # 服务器启动与访问模式切换
├── tests/                   # 离线回归测试
├── data/
│   └── offmarket_intel.db   # SQLite 结构化存储库（运行后自动创建）
├── api/
│   └── index.py             # Vercel Serverless Python 入口
├── requirements.txt         # 根目录依赖声明
├── vercel.json              # Vercel 部署配置
└── render.yaml              # Render 部署配置
```

## 新增核心能力（A 股场外信息系统）

1. **多源真实场外数据并发采集**：
   - **上市公司公告**：东方财富 / 沪深交易所官方披露公告接口
   - **机构研报摘要**：东方财富券商研报接口（含评级、机构、分析师、预测 EPS/PE）
   - **财经新闻**：东方财富新闻搜索 API（支持任意代码与主题关键词）+ 新浪财经个股资讯
   - **社区舆情**：东方财富股吧热帖（含真实阅读数、评论数）
   - **实时热点**：东方财富 7×24 财经快讯 + 新浪财经实时滚动热点
2. **多级文本清洗与去重流水线**：
   - HTML 标签/实体剥离、零宽与控制字符清理、来源/原标题/免责声明噪声过滤、空白归一化、正文冗余前缀裁剪；
   - URL 规范化哈希 + 标题归一化指纹 + 字符 3-gram Jaccard 相似度（≥0.78）三级去重，以及 SQLite `UNIQUE(dedup_key)` 跨轮次持久化去重。
3. **相关性/热度排序与后台定时抓取**：
   - 综合标题/正文匹配度、源权威度、真实点击/评论热度、跨源共振度与时间衰减计算相关度与热度分；
   - 内置 `asyncio` 后台定时调度器，支持在前端配置抓取周期、启停任务、增删监控 A 股/关键词并查看每次抓取的原始/清洗/去重日志。

## 后端 API 接口

- `GET /api/intel?q=300750&source=all&sort=relevance&refresh=false`：查询或自动抓取指定 A 股代码/关键词的结构化场外情报
- `POST /api/intel/crawl`：强制触发多源抓取、清洗去重并入库
- `GET /api/intel/hotspots?q=`：获取 7×24 实时财经热点与热词标签
- `GET /api/intel/stats`：查看 SQLite 存储统计、定时调度器状态与抓取审计日志
- `POST /api/intel/scheduler/config` / `run-now` / `targets`：管理定时自动抓取任务

## 本地运行

```bash
cd quanta-finance
python3 -m pip install -r requirements.txt
python3 -m uvicorn backend.main:app --reload --port 8000
```

启动后访问 `http://127.0.0.1:8000` 即可使用（API 文档位于 `http://127.0.0.1:8000/docs`）。
