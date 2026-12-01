# QUANTA 宽塔财经 · 全球实时金融行情终端

前后端分离架构的现代金融行情 Web 应用，采用 **FastAPI (Python)** 作为后端 RESTful 接口服务，前端采用响应式暗黑石墨极简金融 UI，全面适配桌面端与移动端。

## 项目结构

```text
quanta-finance/
├── backend/
│   ├── main.py              # FastAPI 后端服务（行情、全市场检索、盘口深度与逐笔成交接口）
│   └── requirements.txt     # Python 依赖
├── frontend/
│   └── index.html           # 响应式前端应用（通过 fetch 调用后端 /api/* 接口）
├── api/
│   └── index.py             # Vercel Serverless Python 入口
├── requirements.txt         # 根目录依赖声明（供 Vercel/Render 自动识别）
├── vercel.json              # Vercel 一键部署配置
└── render.yaml              # Render 一键部署配置
```

## 后端 API 接口

- `GET /api/markets?category=US|CN|HK|INDEX|ALL`：获取分市场行情列表与迷你走势数据
- `GET /api/search?q=NVDA`：全市场股票检索（支持代码、中英文名称、拼音首字母及任意有效代码）
- `GET /api/quote/{symbol}?period=1D|5D|1M|3M|1Y`：获取个股实时报价、多周期 OHLCV 走势、五档盘口、逐笔成交及同行对比

## 本地运行

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

启动后浏览器访问 `http://127.0.0.1:8000` 即可使用（接口文档位于 `http://127.0.0.1:8000/docs`）。

## 一键部署到 Vercel / Render

- **Vercel**：将本项目推送到 GitHub 后，在 Vercel 点击 `Add New Project` 导入该仓库，直接点击 `Deploy` 即可自动同时部署前端与 Python FastAPI 后端。
- **Render**：在 Render 点击 `New +` -> `Web Service` 导入该 GitHub 仓库，Build Command 填 `pip install -r requirements.txt`，Start Command 填 `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`。
