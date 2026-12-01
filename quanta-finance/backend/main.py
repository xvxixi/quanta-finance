import hashlib
import math
import os
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="QUANTA Finance API", version="1.0.0")

# 允许前后端分离跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 内置全球主流股票与指数数据库（覆盖美股、A股、港股、核心指数）
STOCK_DB: List[Dict] = [
    # 美股 US
    {"symbol": "NVDA", "name": "英伟达", "en": "NVIDIA Corp", "py": "ywd", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "半导体", "base": 138.60, "cap": "3.40万亿", "pe": 54.2, "pb": 48.6, "eps": 2.56, "div": "0.03%"},
    {"symbol": "AAPL", "name": "苹果", "en": "Apple Inc", "py": "pg", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "消费电子", "base": 237.33, "cap": "3.58万亿", "pe": 38.4, "pb": 52.1, "eps": 6.18, "div": "0.42%"},
    {"symbol": "MSFT", "name": "微软", "en": "Microsoft Corp", "py": "wr", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "云计算", "base": 423.46, "cap": "3.15万亿", "pe": 35.1, "pb": 11.4, "eps": 12.06, "div": "0.71%"},
    {"symbol": "TSLA", "name": "特斯拉", "en": "Tesla Inc", "py": "tsl", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "新能源汽车", "base": 345.16, "cap": "1.11万亿", "pe": 94.8, "pb": 15.2, "eps": 3.64, "div": "0.00%"},
    {"symbol": "GOOGL", "name": "谷歌", "en": "Alphabet Inc", "py": "gg", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "互联网", "base": 170.49, "cap": "2.09万亿", "pe": 22.6, "pb": 6.8, "eps": 7.54, "div": "0.47%"},
    {"symbol": "AMZN", "name": "亚马逊", "en": "Amazon.com Inc", "py": "ymx", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "电商与云", "base": 207.89, "cap": "2.18万亿", "pe": 44.5, "pb": 8.4, "eps": 4.67, "div": "0.00%"},
    {"symbol": "META", "name": "Meta", "en": "Meta Platforms", "py": "meta", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "社交传媒", "base": 574.32, "cap": "1.45万亿", "pe": 27.1, "pb": 8.9, "eps": 21.19, "div": "0.35%"},
    {"symbol": "AMD", "name": "超威半导体", "en": "AMD Inc", "py": "cwbd", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "半导体", "base": 137.18, "cap": "2226亿", "pe": 121.4, "pb": 3.9, "eps": 1.13, "div": "0.00%"},
    {"symbol": "TSM", "name": "台积电", "en": "TSMC", "py": "tjd", "market": "US", "exchange": "NYSE", "currency": "USD", "sector": "半导体", "base": 184.66, "cap": "9578亿", "pe": 29.3, "pb": 7.6, "eps": 6.30, "div": "1.34%"},
    {"symbol": "AVGO", "name": "博通", "en": "Broadcom Inc", "py": "bt", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "半导体", "base": 162.08, "cap": "7569亿", "pe": 68.2, "pb": 10.5, "eps": 2.38, "div": "1.30%"},
    {"symbol": "BABA", "name": "阿里巴巴", "en": "Alibaba Group", "py": "albb", "market": "US", "exchange": "NYSE", "currency": "USD", "sector": "电商平台", "base": 87.36, "cap": "2085亿", "pe": 18.2, "pb": 1.4, "eps": 4.80, "div": "1.14%"},
    {"symbol": "PDD", "name": "拼多多", "en": "PDD Holdings", "py": "pdd", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "电商平台", "base": 96.45, "cap": "1339亿", "pe": 9.8, "pb": 3.7, "eps": 9.84, "div": "0.00%"},
    # 沪深 A股 CN
    {"symbol": "SH600519", "name": "贵州茅台", "en": "Kweichow Moutai", "py": "gzmt", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "白酒消费", "base": 1528.00, "cap": "1.92万亿", "pe": 22.8, "pb": 8.4, "eps": 67.02, "div": "3.26%"},
    {"symbol": "SZ300750", "name": "宁德时代", "en": "CATL", "py": "ndsd", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "动力电池", "base": 265.40, "cap": "1.17万亿", "pe": 23.4, "pb": 5.1, "eps": 11.34, "div": "1.89%"},
    {"symbol": "SZ002594", "name": "比亚迪", "en": "BYD Co", "py": "byd", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "新能源汽车", "base": 284.60, "cap": "8280亿", "pe": 24.1, "pb": 5.3, "eps": 11.81, "div": "1.08%"},
    {"symbol": "SH601318", "name": "中国平安", "en": "Ping An", "py": "zgpa", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "保险金融", "base": 53.85, "cap": "9806亿", "pe": 8.6, "pb": 1.0, "eps": 6.26, "div": "4.51%"},
    {"symbol": "SH600036", "name": "招商银行", "en": "CMB", "py": "zsyh", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "商业银行", "base": 37.92, "cap": "9563亿", "pe": 6.4, "pb": 0.9, "eps": 5.93, "div": "5.20%"},
    {"symbol": "SH688981", "name": "中芯国际", "en": "SMIC", "py": "zxgj", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "半导体", "base": 89.45, "cap": "7132亿", "pe": 148.2, "pb": 4.8, "eps": 0.60, "div": "0.00%"},
    {"symbol": "SZ000858", "name": "五粮液", "en": "Wuliangye", "py": "wly", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "白酒消费", "base": 146.20, "cap": "5674亿", "pe": 17.5, "pb": 4.2, "eps": 8.35, "div": "3.19%"},
    {"symbol": "SZ300059", "name": "东方财富", "en": "East Money", "py": "dfcf", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "互联网券商", "base": 25.18, "cap": "3975亿", "pe": 46.8, "pb": 5.2, "eps": 0.54, "div": "0.16%"},
    {"symbol": "SH601138", "name": "工业富联", "en": "Foxconn Industrial", "py": "gyfl", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "算力硬件", "base": 22.84, "cap": "4536亿", "pe": 19.6, "pb": 3.1, "eps": 1.17, "div": "2.54%"},
    {"symbol": "SH600900", "name": "长江电力", "en": "Yangtze Power", "py": "cjdl", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "公用事业", "base": 27.65, "cap": "6765亿", "pe": 21.4, "pb": 3.2, "eps": 1.29, "div": "2.96%"},
    # 港股 HK
    {"symbol": "HK00700", "name": "腾讯控股", "en": "Tencent", "py": "txkg", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "互联网", "base": 398.40, "cap": "3.70万亿", "pe": 21.5, "pb": 3.9, "eps": 18.53, "div": "0.85%"},
    {"symbol": "HK09988", "name": "阿里巴巴-W", "en": "Alibaba HK", "py": "albb", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "电商平台", "base": 83.95, "cap": "1.61万亿", "pe": 17.8, "pb": 1.4, "eps": 4.72, "div": "1.18%"},
    {"symbol": "HK03690", "name": "美团-W", "en": "Meituan", "py": "mt", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "本地生活", "base": 168.70, "cap": "1.03万亿", "pe": 31.2, "pb": 5.8, "eps": 5.41, "div": "0.00%"},
    {"symbol": "HK01810", "name": "小米集团-W", "en": "Xiaomi", "py": "xmjt", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "智能硬件", "base": 28.45, "cap": "7108亿", "pe": 35.6, "pb": 3.7, "eps": 0.80, "div": "0.00%"},
    {"symbol": "HK00941", "name": "中国移动", "en": "China Mobile", "py": "zgyd", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "电信运营", "base": 72.10, "cap": "1.55万亿", "pe": 10.6, "pb": 1.1, "eps": 6.80, "div": "6.72%"},
    {"symbol": "HK09618", "name": "京东集团-SW", "en": "JD.com", "py": "jdjt", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "电商平台", "base": 144.20, "cap": "4580亿", "pe": 12.1, "pb": 1.8, "eps": 11.92, "div": "2.05%"},
    # 指数 INDEX
    {"symbol": "NDX", "name": "纳斯达克100", "en": "NASDAQ 100", "py": "nsdk", "market": "INDEX", "exchange": "NASDAQ", "currency": "USD", "sector": "全球指数", "base": 20930.37, "cap": "--", "pe": 32.1, "pb": 7.8, "eps": 0.0, "div": "0.78%"},
    {"symbol": "SPX", "name": "标普500", "en": "S&P 500", "py": "bp500", "market": "INDEX", "exchange": "NYSE", "currency": "USD", "sector": "全球指数", "base": 6032.38, "cap": "--", "pe": 27.4, "pb": 5.1, "eps": 0.0, "div": "1.25%"},
    {"symbol": "SH000001", "name": "上证指数", "en": "SSE Composite", "py": "szzs", "market": "INDEX", "exchange": "SSE", "currency": "CNY", "sector": "全球指数", "base": 3326.46, "cap": "--", "pe": 14.2, "pb": 1.3, "eps": 0.0, "div": "2.85%"},
    {"symbol": "SZ399001", "name": "深证成指", "en": "SZSE Component", "py": "szcz", "market": "INDEX", "exchange": "SZSE", "currency": "CNY", "sector": "全球指数", "base": 10611.72, "cap": "--", "pe": 24.8, "pb": 2.2, "eps": 0.0, "div": "1.62%"},
    {"symbol": "HSI", "name": "恒生指数", "en": "Hang Seng Index", "py": "hszs", "market": "INDEX", "exchange": "HKEX", "currency": "HKD", "sector": "全球指数", "base": 19423.61, "cap": "--", "pe": 9.8, "pb": 1.0, "eps": 0.0, "div": "4.10%"},
]

STOCK_MAP: Dict[str, Dict] = {s["symbol"].upper(): s for s in STOCK_DB}


def _seed_int(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def _normalize_symbol(raw: str) -> str:
    s = raw.strip().upper()
    if s.isdigit():
        if len(s) == 6:
            if s.startswith(("6", "9")):
                return f"SH{s}"
            elif s.startswith(("0", "3")):
                return f"SZ{s}"
            else:
                return f"BJ{s}"
        elif len(s) in (4, 5):
            return f"HK{s.zfill(5)}"
    return s


def _resolve_stock(raw_symbol: str) -> Dict:
    sym = _normalize_symbol(raw_symbol)
    if sym in STOCK_MAP:
        return STOCK_MAP[sym]

    # 支持全市场任意有效代码动态解析
    rng = random.Random(_seed_int(sym))
    if sym.startswith(("SH", "SZ", "BJ")):
        market, exchange, currency = "CN", ("SSE" if sym.startswith("SH") else "SZSE"), "CNY"
        base = round(rng.uniform(8.5, 185.0), 2)
        sector = rng.choice(["高端制造", "生物医药", "信息技术", "新能源", "新材料", "消费电子"])
        name = f"{sym} 证券"
    elif sym.startswith("HK"):
        market, exchange, currency = "HK", "HKEX", "HKD"
        base = round(rng.uniform(4.2, 120.0), 2)
        sector = rng.choice(["互联网", "金融地产", "医药健康", "消费零售"])
        name = f"{sym} 港股"
    else:
        market, exchange, currency = "US", "NASDAQ", "USD"
        base = round(rng.uniform(18.0, 420.0), 2)
        sector = rng.choice(["科技软件", "半导体", "生物科技", "云计算", "金融科技"])
        name = f"{sym} Corp"

    pe = round(rng.uniform(11.0, 48.0), 1)
    eps = round(base / pe, 2)
    return {
        "symbol": sym,
        "name": name,
        "en": f"{sym} Holdings",
        "py": sym.lower(),
        "market": market,
        "exchange": exchange,
        "currency": currency,
        "sector": sector,
        "base": base,
        "cap": f"{round(rng.uniform(45, 2800), 1)}亿",
        "pe": pe,
        "pb": round(rng.uniform(1.2, 9.5), 1),
        "eps": eps,
        "div": f"{round(rng.uniform(0.0, 3.8), 2)}%",
    }


def _generate_series(stock: Dict, period: str = "1D") -> List[Dict]:
    # 使用分钟级时间片使行情平滑且具有实时感
    now = datetime.now()
    bucket = now.strftime("%Y%m%d%H%M")
    rng = random.Random(_seed_int(f"{stock['symbol']}:{period}:{bucket[:10]}"))

    counts = {"1D": 78, "5D": 65, "1M": 44, "3M": 66, "1Y": 90}
    n = counts.get(period, 78)
    vol_scale = {"1D": 0.0032, "5D": 0.0065, "1M": 0.012, "3M": 0.018, "1Y": 0.025}.get(period, 0.0032)

    base = stock["base"]
    drift = rng.uniform(-0.0005, 0.0007)
    price = base * (1 - rng.uniform(-0.015, 0.015))
    series = []

    for i in range(n):
        if period == "1D":
            t = (now - timedelta(minutes=(n - 1 - i) * 3)).strftime("%H:%M")
        elif period == "5D":
            t = (now - timedelta(hours=(n - 1 - i) * 2)).strftime("%m-%d %H:00")
        else:
            step_days = 1 if period == "1M" else (2 if period == "3M" else 4)
            t = (now - timedelta(days=(n - 1 - i) * step_days)).strftime("%Y-%m-%d")

        o = price
        delta = rng.gauss(drift, vol_scale)
        c = max(0.5, o * (1 + delta))
        h = max(o, c) * (1 + abs(rng.gauss(0, vol_scale * 0.55)))
        l = min(o, c) * (1 - abs(rng.gauss(0, vol_scale * 0.55)))
        v = int(rng.uniform(12000, 185000) * (1 + abs(delta) * 40))

        series.append({
            "time": t,
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
            "volume": v,
        })
        price = c

    # 叠加当前分钟级微幅波动
    live_rng = random.Random(_seed_int(f"{stock['symbol']}:{bucket}"))
    jitter = 1 + live_rng.uniform(-0.0018, 0.0018)
    last = series[-1]
    last["close"] = round(last["close"] * jitter, 2)
    last["high"] = round(max(last["high"], last["close"]), 2)
    last["low"] = round(min(last["low"], last["close"]), 2)
    return series


def _build_summary(stock: Dict) -> Dict:
    series = _generate_series(stock, "1D")
    prev_close = stock["base"]
    current = series[-1]["close"]
    change = round(current - prev_close, 2)
    change_pct = round((change / prev_close) * 100, 2) if prev_close else 0.0
    spark = [pt["close"] for pt in series[::4]]
    return {
        "symbol": stock["symbol"],
        "name": stock["name"],
        "en": stock["en"],
        "market": stock["market"],
        "exchange": stock["exchange"],
        "currency": stock["currency"],
        "sector": stock["sector"],
        "price": current,
        "change": change,
        "change_pct": change_pct,
        "sparkline": spark,
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/api/markets")
def get_markets(category: str = Query("US", description="US | CN | HK | INDEX | ALL")):
    cat = category.upper()
    items = STOCK_DB if cat == "ALL" else [s for s in STOCK_DB if s["market"] == cat]
    return {"category": cat, "items": [_build_summary(s) for s in items]}


@app.get("/api/search")
def search_stocks(q: str = Query("", description="股票代码、名称或拼音")):
    kw = q.strip().lower()
    if not kw:
        return {"query": "", "items": [_build_summary(s) for s in STOCK_DB[:8]]}

    matches = []
    for s in STOCK_DB:
        if (
            kw in s["symbol"].lower()
            or kw in s["name"].lower()
            or kw in s["en"].lower()
            or kw in s["py"].lower()
        ):
            matches.append(_build_summary(s))

    # 如果未精确命中内置列表，且输入符合股票代码格式，动态生成可查标的
    norm = _normalize_symbol(q)
    if not any(m["symbol"] == norm for m in matches) and len(kw) >= 2 and kw.replace(".", "").isalnum():
        dyn = _resolve_stock(norm)
        matches.insert(0, _build_summary(dyn))

    return {"query": q, "items": matches[:12]}


@app.get("/api/quote/{symbol}")
def get_quote(symbol: str, period: str = Query("1D", description="1D | 5D | 1M | 3M | 1Y")):
    stock = _resolve_stock(symbol)
    period_up = period.upper()
    if period_up not in {"1D", "5D", "1M", "3M", "1Y"}:
        period_up = "1D"

    series = _generate_series(stock, period_up)
    day_series = series if period_up == "1D" else _generate_series(stock, "1D")

    prev_close = stock["base"]
    current = day_series[-1]["close"]
    change = round(current - prev_close, 2)
    change_pct = round((change / prev_close) * 100, 2) if prev_close else 0.0

    day_open = day_series[0]["open"]
    day_high = max(p["high"] for p in day_series)
    day_low = min(p["low"] for p in day_series)
    total_vol = sum(p["volume"] for p in day_series)
    total_amt = round(total_vol * current, 2)

    rng = random.Random(_seed_int(f"book:{stock['symbol']}:{datetime.now().strftime('%Y%m%d%H%M')}"))
    step = round(max(0.01, current * 0.0006), 2)
    asks = [
        {"level": f"卖{i}", "price": round(current + step * i, 2), "volume": rng.randint(12, 980)}
        for i in range(5, 0, -1)
    ]
    bids = [
        {"level": f"买{i}", "price": round(max(0.01, current - step * i), 2), "volume": rng.randint(12, 980)}
        for i in range(1, 6)
    ]
    sum_bid = sum(b["volume"] for b in bids)
    sum_ask = sum(a["volume"] for a in asks)
    bid_ratio = round(((sum_bid - sum_ask) / max(1, sum_bid + sum_ask)) * 100, 2)

    now = datetime.now()
    trades = []
    for i in range(8):
        t_str = (now - timedelta(seconds=i * 11)).strftime("%H:%M:%S")
        side = "B" if rng.random() > 0.48 else "S"
        p = round(current + (step if side == "B" else -step) * rng.choice([0, 1]), 2)
        trades.append({"time": t_str, "price": p, "volume": rng.randint(5, 420), "side": side})

    peers = [
        _build_summary(s)
        for s in STOCK_DB
        if s["market"] == stock["market"] and s["symbol"] != stock["symbol"]
    ][:5]

    return {
        "symbol": stock["symbol"],
        "name": stock["name"],
        "en": stock["en"],
        "market": stock["market"],
        "exchange": stock["exchange"],
        "currency": stock["currency"],
        "sector": stock["sector"],
        "price": current,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "open": day_open,
        "high": day_high,
        "low": day_low,
        "volume": total_vol,
        "amount": total_amt,
        "turnover_rate": f"{round(rng.uniform(0.45, 4.85), 2)}%",
        "market_cap": stock["cap"],
        "pe_ttm": stock["pe"],
        "pb": stock["pb"],
        "eps": stock["eps"],
        "dividend_yield": stock["div"],
        "week52_high": round(max(day_high, prev_close * rng.uniform(1.18, 1.48)), 2),
        "week52_low": round(min(day_low, prev_close * rng.uniform(0.62, 0.86)), 2),
        "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "period": period_up,
        "series": series,
        "order_book": {"asks": asks, "bids": bids, "bid_ratio": bid_ratio, "diff": sum_bid - sum_ask},
        "trades": trades,
        "peers": peers,
    }


# 当单服务部署（如 Render 或本地直接启动后端）时，直接托管前端页面
FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.get("/")
def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(str(FRONTEND_INDEX))
    return JSONResponse({"message": "QUANTA Finance API is running. Visit /docs for OpenAPI."})
