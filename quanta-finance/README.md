# QUANTA 宽塔财经 · 全球实时行情与 A 股场外情报终端

前后端分离架构的金融行情与 A 股场外非结构化信息采集分析系统，基于 **FastAPI (Python)** + **SQLite** 构建后端，接入 5 类真实 A 股场外数据源并实现多级清洗去重、相关性/热度排序、实时热点检索及后台定时自动抓取。

## 项目结构

```text
quanta-finance/
├── backend/
│   ├── main.py              # FastAPI 主服务（行情 + 场外情报 API + 后台定时调度器）
│   ├── intel_fetcher.py     # 多源 A 股场外数据并发抓取、清洗、去重与相关性/热度评分引擎
│   ├── intel_store.py       # SQLite 结构化存储、增量去重入库与抓取日志审计
│   └── requirements.txt     # Python 依赖
├── frontend/
│   └── index.html           # 响应式暗黑极简金融终端 UI（含场外舆情、7×24热点、定时任务管理）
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
