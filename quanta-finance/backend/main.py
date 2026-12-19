import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

try:
    from backend import fusion_engine, intel_fetcher, intel_store, market_data
except ImportError:
    import fusion_engine
    import intel_fetcher
    import intel_store
    import market_data


# ==================== SCHEDULER STATE ====================

SCHEDULER_STATE: Dict[str, Any] = {
    "enabled": True,
    "interval_minutes": 10,
    "running": False,
    "is_crawling": False,
    "last_run_at": "",
    "next_run_at": "",
    "runs_count": 0,
    "last_summary": "",
}
_scheduler_task: Optional[asyncio.Task] = None


async def run_scheduled_cycle(trigger_type: str = "scheduled") -> Dict[str, Any]:
    """Crawl all enabled watched targets and persist cleaned/deduped data to SQLite."""
    if SCHEDULER_STATE["is_crawling"]:
        return {"status": "busy", "message": "已有抓取任务正在执行"}

    SCHEDULER_STATE["is_crawling"] = True
    targets = [t for t in intel_store.list_watched_targets() if t.get("enabled")]
    total_raw = 0
    total_clean = 0
    total_inserted = 0
    total_dropped = 0
    crawled_keys = []

    try:
        for t in targets:
            qk = t["query_key"]
            try:
                res = await intel_fetcher.crawl_offmarket_intel(qk)
                saved = intel_store.upsert_intel_items(res["items"])
                intel_store.record_crawl_job(
                    query_key=res["target"]["query_key"],
                    trigger_type=trigger_type,
                    sources_used=res["sources_used"],
                    raw_count=res["raw_count"],
                    clean_count=res["clean_count"],
                    saved_count=saved["inserted"],
                    dedup_dropped=res["dedup_dropped"],
                    duration_ms=res["duration_ms"],
                    status="ok",
                    message=f"新增 {saved['inserted']} 条，更新 {saved['updated']} 条",
                )
                intel_store.mark_target_crawled(qk)
                total_raw += res["raw_count"]
                total_clean += res["clean_count"]
                total_inserted += saved["inserted"]
                total_dropped += res["dedup_dropped"]
                crawled_keys.append(qk)
            except Exception as e:
                intel_store.record_crawl_job(
                    query_key=qk,
                    trigger_type=trigger_type,
                    sources_used=[],
                    raw_count=0,
                    clean_count=0,
                    saved_count=0,
                    dedup_dropped=0,
                    duration_ms=0,
                    status="error",
                    message=str(e)[:160],
                )
            await asyncio.sleep(0.3)

        now = datetime.now()
        SCHEDULER_STATE["last_run_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
        SCHEDULER_STATE["runs_count"] += 1
        SCHEDULER_STATE["last_summary"] = (
            f"完成 {len(crawled_keys)} 个监控标的抓取：原始 {total_raw} 条 -> 清洗去重 {total_clean} 条（剔重 {total_dropped} 条，新增入库 {total_inserted} 条）"
        )
        return {
            "status": "ok",
            "targets": crawled_keys,
            "raw_count": total_raw,
            "clean_count": total_clean,
            "inserted": total_inserted,
            "dedup_dropped": total_dropped,
            "summary": SCHEDULER_STATE["last_summary"],
        }
    finally:
        SCHEDULER_STATE["is_crawling"] = False


async def _scheduler_loop() -> None:
    SCHEDULER_STATE["running"] = True
    try:
        await asyncio.sleep(2.0)
        stats = intel_store.get_storage_stats()
        if SCHEDULER_STATE["enabled"] and stats["total_items"] == 0:
            await run_scheduled_cycle(trigger_type="auto_init")

        while True:
            interval_sec = max(60, int(SCHEDULER_STATE["interval_minutes"]) * 60)
            next_dt = datetime.now() + timedelta(seconds=interval_sec)
            SCHEDULER_STATE["next_run_at"] = next_dt.strftime("%Y-%m-%d %H:%M:%S")
            waited = 0
            while waited < interval_sec:
                await asyncio.sleep(min(5, interval_sec - waited))
                waited += 5
                new_interval = max(60, int(SCHEDULER_STATE["interval_minutes"]) * 60)
                if new_interval != interval_sec:
                    interval_sec = new_interval
                    break
            if SCHEDULER_STATE["enabled"]:
                await run_scheduled_cycle(trigger_type="scheduled")
    except asyncio.CancelledError:
        SCHEDULER_STATE["running"] = False
        raise


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _scheduler_task
    intel_store.init_db()
    if not os.getenv("VERCEL") and not os.getenv("QUANTA_DISABLE_SCHEDULER"):
        _scheduler_task = asyncio.create_task(_scheduler_loop())
    try:
        yield
    finally:
        if _scheduler_task and not _scheduler_task.done():
            _scheduler_task.cancel()
            try:
                await _scheduler_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="QUANTA Finance, Quant & Off-Market Intelligence API", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== MARKET CATALOG ====================

STOCK_DB: List[Dict] = [
    # 沪深 A股 CN
    {"symbol": "SZ300750", "name": "宁德时代", "en": "CATL", "py": "ndsd", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "动力电池", "base": 202.12, "cap": "8900亿", "pe": 10.9, "pb": 3.5, "eps": 11.34, "div": "1.89%"},
    {"symbol": "SH688981", "name": "中芯国际", "en": "SMIC", "py": "zxgj", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "半导体", "base": 89.45, "cap": "7132亿", "pe": 148.2, "pb": 4.8, "eps": 0.60, "div": "0.00%"},
    {"symbol": "SZ002594", "name": "比亚迪", "en": "BYD Co", "py": "byd", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "新能源汽车", "base": 284.60, "cap": "8280亿", "pe": 24.1, "pb": 5.3, "eps": 11.81, "div": "1.08%"},
    {"symbol": "SH600519", "name": "贵州茅台", "en": "Kweichow Moutai", "py": "gzmt", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "白酒消费", "base": 1525.52, "cap": "1.92万亿", "pe": 22.8, "pb": 8.4, "eps": 67.02, "div": "3.26%"},
    {"symbol": "SH601318", "name": "中国平安", "en": "Ping An", "py": "zgpa", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "保险金融", "base": 53.85, "cap": "9806亿", "pe": 8.6, "pb": 1.0, "eps": 6.26, "div": "4.51%"},
    {"symbol": "SH600036", "name": "招商银行", "en": "CMB", "py": "zsyh", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "商业银行", "base": 37.92, "cap": "9563亿", "pe": 6.4, "pb": 0.9, "eps": 5.93, "div": "5.20%"},
    {"symbol": "SZ000858", "name": "五粮液", "en": "Wuliangye", "py": "wly", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "白酒消费", "base": 146.20, "cap": "5674亿", "pe": 17.5, "pb": 4.2, "eps": 8.35, "div": "3.19%"},
    {"symbol": "SZ300059", "name": "东方财富", "en": "East Money", "py": "dfcf", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "互联网券商", "base": 25.18, "cap": "3975亿", "pe": 46.8, "pb": 5.2, "eps": 0.54, "div": "0.16%"},
    {"symbol": "SH601138", "name": "工业富联", "en": "Foxconn Industrial", "py": "gyfl", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "算力硬件", "base": 22.84, "cap": "4536亿", "pe": 19.6, "pb": 3.1, "eps": 1.17, "div": "2.54%"},
    {"symbol": "SH600900", "name": "长江电力", "en": "Yangtze Power", "py": "cjdl", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "公用事业", "base": 27.65, "cap": "6765亿", "pe": 21.4, "pb": 3.2, "eps": 1.29, "div": "2.96%"},
    {"symbol": "SH688256", "name": "寒武纪", "en": "Cambricon", "py": "hwj", "market": "CN", "exchange": "SSE", "currency": "CNY", "sector": "AI芯片", "base": 528.00, "cap": "2204亿", "pe": 0.0, "pb": 39.2, "eps": -1.85, "div": "0.00%"},
    {"symbol": "SZ000001", "name": "平安银行", "en": "Ping An Bank", "py": "payh", "market": "CN", "exchange": "SZSE", "currency": "CNY", "sector": "商业银行", "base": 11.68, "cap": "2267亿", "pe": 4.9, "pb": 0.5, "eps": 2.38, "div": "6.15%"},
    # 美股 US
    {"symbol": "NVDA", "name": "英伟达", "en": "NVIDIA Corp", "py": "ywd", "market": "US", "exchange": "NASDAQ", "currency": "USD", "sector": "半导体", "base": 132.82, "cap": "3.26万亿", "pe": 54.2, "pb": 48.6, "eps": 2.56, "div": "0.03%"},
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
    # 港股 HK
    {"symbol": "HK00700", "name": "腾讯控股", "en": "Tencent", "py": "txkg", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "互联网", "base": 349.40, "cap": "3.24万亿", "pe": 21.5, "pb": 3.9, "eps": 18.53, "div": "0.85%"},
    {"symbol": "HK09988", "name": "阿里巴巴-W", "en": "Alibaba HK", "py": "albb", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "电商平台", "base": 83.95, "cap": "1.61万亿", "pe": 17.8, "pb": 1.4, "eps": 4.72, "div": "1.18%"},
    {"symbol": "HK03690", "name": "美团-W", "en": "Meituan", "py": "mt", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "本地生活", "base": 168.70, "cap": "1.03万亿", "pe": 31.2, "pb": 5.8, "eps": 5.41, "div": "0.00%"},
    {"symbol": "HK01810", "name": "小米集团-W", "en": "Xiaomi", "py": "xmjt", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "智能硬件", "base": 28.45, "cap": "7108亿", "pe": 35.6, "pb": 3.7, "eps": 0.80, "div": "0.00%"},
    {"symbol": "HK00941", "name": "中国移动", "en": "China Mobile", "py": "zgyd", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "电信运营", "base": 72.10, "cap": "1.55万亿", "pe": 10.6, "pb": 1.1, "eps": 6.80, "div": "6.72%"},
    {"symbol": "HK09618", "name": "京东集团-SW", "en": "JD.com", "py": "jdjt", "market": "HK", "exchange": "HKEX", "currency": "HKD", "sector": "电商平台", "base": 144.20, "cap": "4580亿", "pe": 12.1, "pb": 1.8, "eps": 11.92, "div": "2.05%"},
    # 指数 INDEX
    {"symbol": "SH000001", "name": "上证指数", "en": "SSE Composite", "py": "szzs", "market": "INDEX", "exchange": "SSE", "currency": "CNY", "sector": "大盘指数", "base": 3652.71, "cap": "--", "pe": 14.2, "pb": 1.3, "eps": 0.0, "div": "2.85%"},
    {"symbol": "SH000300", "name": "沪深300", "en": "CSI 300", "py": "hs300", "market": "INDEX", "exchange": "SSE", "currency": "CNY", "sector": "大盘指数", "base": 4016.95, "cap": "--", "pe": 13.5, "pb": 1.4, "eps": 0.0, "div": "2.90%"},
    {"symbol": "SZ399006", "name": "创业板指", "en": "ChiNext Index", "py": "cybz", "market": "INDEX", "exchange": "SZSE", "currency": "CNY", "sector": "大盘指数", "base": 2339.31, "cap": "--", "pe": 33.2, "pb": 4.1, "eps": 0.0, "div": "1.10%"},
    {"symbol": "SZ399001", "name": "深证成指", "en": "SZSE Component", "py": "szcz", "market": "INDEX", "exchange": "SZSE", "currency": "CNY", "sector": "大盘指数", "base": 10611.72, "cap": "--", "pe": 24.8, "pb": 2.2, "eps": 0.0, "div": "1.62%"},
    {"symbol": "HSI", "name": "恒生指数", "en": "Hang Seng Index", "py": "hszs", "market": "INDEX", "exchange": "HKEX", "currency": "HKD", "sector": "全球指数", "base": 19423.61, "cap": "--", "pe": 9.8, "pb": 1.0, "eps": 0.0, "div": "4.10%"},
    {"symbol": "NDX", "name": "纳斯达克100", "en": "NASDAQ 100", "py": "nsdk", "market": "INDEX", "exchange": "NASDAQ", "currency": "USD", "sector": "全球指数", "base": 20930.37, "cap": "--", "pe": 32.1, "pb": 7.8, "eps": 0.0, "div": "0.78%"},
]

STOCK_MAP: Dict[str, Dict] = {s["symbol"].upper(): s for s in STOCK_DB}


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


def _resolve_stock(raw_symbol: str, custom_name: str = "") -> Dict:
    sym = _normalize_symbol(raw_symbol)
    if sym in STOCK_MAP:
        return STOCK_MAP[sym]

    if sym.startswith(("SH", "SZ", "BJ")):
        market, exchange, currency = "CN", ("SSE" if sym.startswith("SH") else ("SZSE" if sym.startswith("SZ") else "BSE")), "CNY"
        sector = "沪深A股"
        code6 = sym[2:]
        name = custom_name or intel_fetcher.KNOWN_ASHARES.get(code6) or f"{sym} A股"
    elif sym.startswith("HK"):
        market, exchange, currency = "HK", "HKEX", "HKD"
        sector = "港股"
        name = custom_name or f"{sym} 港股"
    else:
        market, exchange, currency = "US", "NASDAQ", "USD"
        sector = "美股"
        name = custom_name or f"{sym} Corp"

    return {
        "symbol": sym,
        "name": name,
        "en": f"{sym}",
        "py": sym.lower(),
        "market": market,
        "exchange": exchange,
        "currency": currency,
        "sector": sector,
        "base": 0.0,
        "cap": "--",
        "pe": "--",
        "pb": "--",
        "eps": "--",
        "div": "--",
    }


def _build_summary_with_live(stock: Dict, live: Optional[Dict[str, Any]]) -> Dict:
    if live:
        price = live["price"]
        prev = live["prev_close"]
        change = live["change"]
        pct = live["change_pct"]
        # Simple 5-point sparkline anchored to open/low/high/close
        spark = [prev, live.get("open", prev), live.get("low", price), live.get("high", price), price]
    else:
        price = 0.0
        change = 0.0
        pct = 0.0
        spark = []
    return {
        "symbol": stock["symbol"],
        "name": (live.get("name") if live and live.get("name") else None) or stock["name"],
        "en": stock["en"],
        "market": stock["market"],
        "exchange": stock["exchange"],
        "currency": stock["currency"],
        "sector": stock["sector"],
        "price": price,
        "change": change,
        "change_pct": pct,
        "sparkline": spark,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "akshare_available": market_data.ak is not None,
        "scheduler": SCHEDULER_STATE,
    }


@app.get("/api/markets")
async def get_markets(category: str = Query("CN", description="CN | US | HK | INDEX | ALL")):
    cat = category.upper()
    items = STOCK_DB if cat == "ALL" else [s for s in STOCK_DB if s["market"] == cat]
    live_map = await market_data.fetch_batch_realtime_quotes([s["symbol"] for s in items])
    return {"category": cat, "items": [_build_summary_with_live(s, live_map.get(s["symbol"])) for s in items]}


@app.get("/api/search")
async def search_stocks(q: str = Query("", description="股票代码、名称或拼音")):
    kw = q.strip().lower()
    if not kw:
        items = STOCK_DB[:8]
        live_map = await market_data.fetch_batch_realtime_quotes([s["symbol"] for s in items])
        return {"query": "", "items": [_build_summary_with_live(s, live_map.get(s["symbol"])) for s in items]}

    candidates: List[Dict] = []
    seen = set()
    for s in STOCK_DB:
        if (
            kw in s["symbol"].lower()
            or kw in s["name"].lower()
            or kw in s["en"].lower()
            or kw in s["py"].lower()
        ):
            candidates.append(s)
            seen.add(s["symbol"])

    if len(candidates) < 6:
        try:
            async with httpx.AsyncClient(timeout=4.0, headers=intel_fetcher.HEADERS) as client:
                r = await client.get(
                    "https://searchapi.eastmoney.com/api/suggest/get",
                    params={
                        "input": q.strip(),
                        "type": 14,
                        "token": "D43BF722C8E33BDC906FB84D85E326E8",
                        "count": 6,
                    },
                )
                rows = r.json().get("QuotationCodeTable", {}).get("Data") or []
                for row in rows:
                    if str(row.get("Classify") or "") != "AStock":
                        continue
                    code6 = str(row.get("Code") or "")
                    name = str(row.get("Name") or "")
                    if len(code6) == 6 and code6.isdigit():
                        mkt = str(row.get("MktNum") or "")
                        prefix = "SH" if mkt == "1" else ("SZ" if mkt == "0" else "BJ")
                        sym = f"{prefix}{code6}"
                        if sym not in seen:
                            STOCK_MAP[sym] = _resolve_stock(sym, custom_name=name)
                            candidates.append(STOCK_MAP[sym])
                            seen.add(sym)
        except Exception:
            pass

    norm = _normalize_symbol(q)
    if norm not in seen and len(kw) >= 2 and kw.replace(".", "").isalnum():
        candidates.insert(0, _resolve_stock(norm))

    candidates = candidates[:12]
    live_map = await market_data.fetch_batch_realtime_quotes([s["symbol"] for s in candidates])
    return {"query": q, "items": [_build_summary_with_live(s, live_map.get(s["symbol"])) for s in candidates]}


@app.get("/api/quote/{symbol}")
async def get_quote(
    symbol: str,
    period: str = Query("3M", description="1D | 5D | 1M | 3M | 6M | 1Y | WEEK | MONTH"),
):
    sym = _normalize_symbol(symbol)
    if sym not in STOCK_MAP and sym.startswith(("SH", "SZ", "BJ")) and len(sym) == 8:
        try:
            async with httpx.AsyncClient(timeout=4.0, headers=intel_fetcher.HEADERS) as client:
                target = await intel_fetcher.resolve_ashare_target(client, sym)
                if target.get("stock_name") and target["stock_name"] != sym:
                    STOCK_MAP[sym] = _resolve_stock(sym, custom_name=target["stock_name"])
        except Exception:
            pass

    stock = _resolve_stock(sym)
    period_up = period.upper()
    valid_periods = {"1D", "5D", "1M", "3M", "6M", "1Y", "WEEK", "MONTH"}
    if period_up not in valid_periods:
        period_up = "3M"

    q_cache_key = f"quote_resp:{sym}:{period_up}"
    q_cached = market_data._cache_get(q_cache_key)
    if q_cached is not None:
        return q_cached

    is_intraday = period_up in {"1D", "5D"}
    peer_stocks = [s for s in STOCK_DB if s["market"] == stock["market"] and s["symbol"] != stock["symbol"]][:5]

    # Map period -> (freq, fetch_limit, display_bars)
    kline_cfg = {
        "1M": ("day", 120, 24),
        "3M": ("day", 160, 66),
        "6M": ("day", 220, 130),
        "1Y": ("day", 320, 240),
        "WEEK": ("week", 180, 104),
        "MONTH": ("month", 140, 60),
    }

    # Concurrent real data fetches (zero synthetic fallbacks)
    spot_task = market_data.fetch_eastmoney_spot(sym) if sym.startswith(("SH", "SZ", "BJ")) else asyncio.sleep(0, result=None)
    trades_task = market_data.fetch_recent_trades(sym, limit=10) if market_data.is_ashare_stock(sym) else asyncio.sleep(0, result=[])
    batch_syms = [sym] + [p["symbol"] for p in peer_stocks]
    batch_task = market_data.fetch_batch_realtime_quotes(batch_syms)

    if is_intraday:
        ndays = 1 if period_up == "1D" else 5
        intraday_task = market_data.fetch_intraday_series(sym, ndays=ndays)
        daily_task = market_data.fetch_kline_df(sym, "day", 260)
        spot, live_trades, batch_map, intraday_res, (df_daily, daily_src) = await asyncio.gather(
            spot_task, trades_task, batch_task, intraday_task, daily_task
        )
        df_kline, kline_src = df_daily, daily_src
    else:
        freq, fetch_lim, _ = kline_cfg[period_up]
        kline_task = market_data.fetch_kline_df(sym, freq, fetch_lim)
        spot, live_trades, batch_map, (df_kline, kline_src) = await asyncio.gather(
            spot_task, trades_task, batch_task, kline_task
        )
        intraday_res = None

    live_qt = batch_map.get(sym)

    # Resolve real name, sector
    name = (spot.get("name") if spot and spot.get("name") else None) or (live_qt.get("name") if live_qt else None) or stock["name"]
    sector = (spot.get("sector") if spot and spot.get("sector") else None) or stock["sector"]

    # Compute quant indicators on real daily/weekly/monthly K-lines
    quant_pack: Dict[str, Any] = {"series": [], "anomalies": [], "quant_summary": {}, "week52_high": 0.0, "week52_low": 0.0}
    if df_kline is not None and not df_kline.empty:
        disp_bars = 90 if is_intraday else kline_cfg[period_up][2]
        is_daily_bar = True if is_intraday else (kline_cfg[period_up][0] == "day")
        quant_pack = market_data.compute_quant_indicators(
            df_kline, sym, stock_name=name, display_bars=disp_bars, is_daily=is_daily_bar
        )

    if is_intraday and intraday_res and intraday_res.get("series"):
        series = intraday_res["series"]
        anomalies = intraday_res.get("anomalies", [])
        data_source = intraday_res.get("source", "eastmoney_intraday")
    elif quant_pack["series"]:
        series = quant_pack["series"]
        anomalies = quant_pack["anomalies"]
        data_source = kline_src
    else:
        series = []
        anomalies = []
        data_source = "unavailable"

    # Merge real Eastmoney Spot + real Tencent QT (both 100% real exchange feeds)
    src_spot = spot or {}
    src_qt = live_qt or {}
    last_bar = series[-1] if series else {}
    prev_bar = series[-2] if len(series) >= 2 else {}

    current = src_spot.get("price") or src_qt.get("price") or last_bar.get("close", 0.0)
    prev_close = src_spot.get("prev_close") or src_qt.get("prev_close") or prev_bar.get("close", current)
    change = src_spot.get("change") if src_spot.get("price") else (src_qt.get("change") if src_qt.get("price") else round(current - prev_close, 2))
    change_pct = src_spot.get("change_pct") if src_spot.get("price") else (src_qt.get("change_pct") if src_qt.get("price") else (round((change / prev_close) * 100, 2) if prev_close else 0.0))
    day_open = src_spot.get("open") or src_qt.get("open") or last_bar.get("open", current)
    day_high = src_spot.get("high") or src_qt.get("high") or last_bar.get("high", current)
    day_low = src_spot.get("low") or src_qt.get("low") or last_bar.get("low", current)
    total_vol = src_spot.get("volume") or src_qt.get("volume") or last_bar.get("volume", 0)
    total_amt = src_spot.get("amount") or src_qt.get("amount") or 0.0
    turnover_rate = (src_spot.get("turnover_rate") if src_spot.get("turnover_rate") not in (None, "--") else None) or src_qt.get("turnover_rate") or "--"
    volume_ratio = src_spot.get("volume_ratio") or src_qt.get("volume_ratio") or quant_pack["quant_summary"].get("vol_ratio")
    market_cap = (src_spot.get("market_cap") if src_spot.get("market_cap") not in (None, "--") else None) or src_qt.get("market_cap") or "--"
    float_cap = (src_spot.get("float_cap") if src_spot.get("float_cap") not in (None, "--") else None) or src_qt.get("float_cap") or "--"
    pe_ttm = (src_spot.get("pe_ttm") if src_spot.get("pe_ttm") not in (None, "--") else None) or src_qt.get("pe_ttm") or "--"
    pb = (src_spot.get("pb") if src_spot.get("pb") not in (None, "--") else None) or src_qt.get("pb") or "--"
    eps = (src_spot.get("eps") if src_spot.get("eps") not in (None, "--") else None) or src_qt.get("eps") or "--"
    limit_up_price = src_qt.get("limit_up_price")
    limit_down_price = src_qt.get("limit_down_price")
    order_book = src_spot.get("order_book") or src_qt.get("order_book") or {"asks": [], "bids": [], "bid_ratio": 0.0, "diff": 0}
    fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    market_time = src_qt.get("quote_time") or ""
    quote_time = market_time or fetched_at

    # Real trades: Eastmoney details/get -> fallback explicitly tagged as 1-min inferred (never mislabeled as raw tick)
    trades = live_trades or []
    trades_is_inferred = False
    trades_source = "eastmoney_tick" if trades else "none"
    if not trades and intraday_res and intraday_res.get("series"):
        trades_is_inferred = True
        trades_source = "intraday_1m_inferred"
        tail_bars = intraday_res["series"][-8:][::-1]
        for idx_t, tb in enumerate(tail_bars):
            prev_p = tail_bars[idx_t + 1]["close"] if idx_t + 1 < len(tail_bars) else prev_close
            side = "B" if tb["close"] >= prev_p else "S"
            trades.append({"time": tb["time"], "price": tb["close"], "volume": tb["volume"], "side": side})

    peers = [_build_summary_with_live(p, batch_map.get(p["symbol"])) for p in peer_stocks]
    w52_high = quant_pack["week52_high"] or day_high
    w52_low = quant_pack["week52_low"] or day_low
    w52_bars_used = quant_pack.get("week52_bars_used", 0)

    resp = {
        "symbol": sym,
        "name": name,
        "en": stock["en"],
        "market": stock["market"],
        "exchange": stock["exchange"],
        "currency": stock["currency"],
        "sector": sector,
        "price": current,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "open": day_open,
        "high": day_high,
        "low": day_low,
        "volume": total_vol,
        "amount": total_amt,
        "turnover_rate": turnover_rate,
        "volume_ratio": volume_ratio,
        "market_cap": market_cap,
        "float_cap": float_cap,
        "pe_ttm": pe_ttm,
        "pb": pb,
        "eps": eps,
        "limit_up_price": limit_up_price,
        "limit_down_price": limit_down_price,
        "week52_high": w52_high,
        "week52_low": w52_low,
        "week52_bars_used": w52_bars_used,
        "updated_at": quote_time,
        "market_time": market_time or "--",
        "fetched_at": fetched_at,
        "kline_adjust": "qfq",
        "period": period_up,
        "is_intraday": is_intraday,
        "data_source": data_source,
        "series": series,
        "anomalies": anomalies,
        "quant_summary": quant_pack["quant_summary"],
        "order_book": order_book,
        "trades": trades,
        "trades_source": trades_source,
        "trades_is_inferred": trades_is_inferred,
        "peers": peers,
    }
    return market_data._cache_set(q_cache_key, resp, ttl=25.0)


@app.get("/api/fundflow/{symbol}")
async def get_fundflow(symbol: str, days: int = Query(20, ge=5, le=60)):
    sym = _normalize_symbol(symbol)
    return await market_data.fetch_capital_flow(sym, days=days)


@app.get("/api/compare/{symbol}")
async def get_benchmark_compare(
    symbol: str,
    period: str = Query("3M", description="1M | 3M | 6M | 1Y"),
):
    sym = _normalize_symbol(symbol)
    stock = _resolve_stock(sym)
    spot = await market_data.fetch_eastmoney_spot(sym) if sym.startswith(("SH", "SZ", "BJ")) else None
    name = (spot.get("name") if spot and spot.get("name") else None) or stock["name"]
    sector = (spot.get("sector") if spot and spot.get("sector") else None) or stock["sector"]
    return await market_data.fetch_benchmark_comparison(sym, name, sector, period=period)


# ==================== MULTIMODAL ALIGNMENT & FUSION APIS ====================

def _normalize_fusion_symbol(raw: str) -> str:
    s = (raw or "").strip().upper()
    if "." in s:
        parts = s.split(".")
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in ("SH", "SZ", "BJ"):
            return f"{parts[1]}{parts[0]}"
    return _normalize_symbol(s)


async def compute_fusion_payload(
    symbol: str,
    anchor: str = "",
    lookback_days: int = 14,
    ctrl_lambda: float = 0.35,
    refresh_intel: bool = False,
    use_llm: bool = True,
) -> Dict[str, Any]:
    import pandas as pd

    intel_store.init_db()
    sym = _normalize_fusion_symbol(symbol)
    f_cache_key_llm = f"fusion_resp_llm:{sym}:{anchor}:{lookback_days}:{ctrl_lambda:.2f}"
    f_cache_key_fast = f"fusion_resp_fast:{sym}:{anchor}:{lookback_days}:{ctrl_lambda:.2f}"
    if not refresh_intel:
        # Always prefer warm LLM-enhanced cache first, explicitly marking cached=True & new_tokens=0
        llm_cached = market_data._cache_get(f_cache_key_llm)
        if llm_cached is not None:
            out_cached = dict(llm_cached)
            orig_llm = dict(llm_cached.get("llm_meta") or {})
            if orig_llm:
                orig_llm["cached"] = True
                orig_llm["new_tokens"] = 0
                out_cached["llm_meta"] = orig_llm
            return out_cached
        if not use_llm:
            fast_cached = market_data._cache_get(f_cache_key_fast)
            if fast_cached is not None:
                return fast_cached

    stock = _resolve_stock(sym)
    is_cn = sym.startswith(("SH", "SZ", "BJ")) and len(sym) == 8 and sym[2:].isdigit()
    aliases_init = fusion_engine.build_company_aliases(stock["name"], sym)
    code6 = sym[2:] if is_cn else (aliases_init[0] if aliases_init else stock["name"])

    # Fetch deeper daily K-line history when an explicit historical anchor is requested
    kline_limit = 420 if (anchor and anchor.strip()) else 180
    kline_task = market_data.fetch_kline_df(sym, freq="day", limit=kline_limit)
    qt_task = market_data.fetch_batch_realtime_quotes([sym])
    ff_task = market_data.fetch_capital_flow(sym, days=20) if is_cn else asyncio.sleep(0, result=None)
    (kline_df, kline_src), qt_map, fundflow = await asyncio.gather(kline_task, qt_task, ff_task)

    if kline_df is None or kline_df.empty:
        return {
            "error": f"未能获取到 {sym} 的真实历史K线数据",
            "supported": False,
        }

    qt_info = qt_map.get(sym) or {}
    stock_name = qt_info.get("name") or stock["name"]
    sector = stock.get("sector") or "A股"
    aliases = fusion_engine.build_company_aliases(stock_name, sym)

    # Enrich full available K-line history so historical anchors have all bars preserved
    quant_pack = market_data.compute_quant_indicators(kline_df, sym, display_bars=len(kline_df))
    enriched_df = pd.DataFrame(quant_pack["series"])

    # Load real off-market items (crawl fresh if empty, requested, or latest stored item is stale > 12h for live anchor)
    stored_items = intel_store.query_intel_items(
        query_key=code6, symbol=sym, source_type="all", sort_by="time", limit=120
    )
    filtered_items = [it for it in stored_items if fusion_engine.is_company_relevant_item(it, aliases, sym)[0]]
    need_fresh_crawl = refresh_intel or len(filtered_items) < 3
    if not need_fresh_crawl and not anchor and filtered_items:
        newest_dt = fusion_engine.parse_timestamp(str(filtered_items[0].get("published_at") or ""), "09:00:00")
        if newest_dt is None or (datetime.now() - newest_dt).total_seconds() > 12 * 3600:
            need_fresh_crawl = True

    if need_fresh_crawl:
        try:
            crawl_res = await intel_fetcher.crawl_offmarket_intel(code6)
            if crawl_res.get("items"):
                intel_store.upsert_intel_items(crawl_res["items"])
                intel_store.record_crawl_job(
                    query_key=crawl_res["target"]["query_key"],
                    trigger_type="fusion_sync",
                    sources_used=crawl_res["sources_used"],
                    raw_count=crawl_res["raw_count"],
                    clean_count=crawl_res["clean_count"],
                    saved_count=len(crawl_res["items"]),
                    dedup_dropped=crawl_res["dedup_dropped"],
                    duration_ms=crawl_res["duration_ms"],
                    status="ok",
                    message="多模态研判同步抓取",
                )
            stored_items = intel_store.query_intel_items(
                query_key=code6, symbol=sym, source_type="all", sort_by="time", limit=120
            )
            filtered_items = [it for it in stored_items if fusion_engine.is_company_relevant_item(it, aliases, sym)[0]]
        except Exception:
            pass

    if filtered_items:
        stored_items = filtered_items

    payload = fusion_engine.build_multimodal_fusion(
        symbol=sym,
        stock_name=stock_name,
        sector=sector,
        kline_df=enriched_df,
        offmarket_items=stored_items,
        fundflow=fundflow,
        anchor=anchor or None,
        lookback_days=lookback_days,
        ctrl_lambda=ctrl_lambda,
        kline_source=kline_src,
        kline_adjust="qfq",
        strict_pre_open=True,
    )
    if payload.get("error"):
        return payload
    if not use_llm:
        payload["llm_meta"] = {
            "enabled": False,
            "pending": bool(fusion_engine._get_llm_config()),
            "provider": "BUPT AI Gateway" if fusion_engine._get_llm_config() else "local_evidence_engine",
            "model": (fusion_engine._get_llm_config() or {}).get("models", ["local_nlp"])[0],
            "stages": [],
            "stage_details": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "new_tokens": 0,
            "latency_ms": 0,
            "cached": False,
        }
        return market_data._cache_set(f_cache_key_fast, payload, ttl=45.0)

    payload = await fusion_engine.enhance_multimodal_with_llm(
        payload,
        kline_df=enriched_df,
        anchor=anchor or None,
        lookback_days=lookback_days,
        ctrl_lambda=ctrl_lambda,
        fundflow=fundflow,
    )
    return market_data._cache_set(f_cache_key_llm, payload, ttl=900.0)


@app.get("/api/fusion/{symbol}")
async def get_multimodal_fusion(
    symbol: str,
    anchor: str = Query("", description="决策基准时点，如 2026-12-10 或 2026-12-10 15:00；留空默认最新收盘日"),
    lookback_days: int = Query(14, ge=3, le=60, description="场外资讯回看天数"),
    ctrl_lambda: float = Query(0.35, ge=0.0, le=0.6, description="路径二新闻控制强度 λ（0.0 表示无新闻基线）"),
    refresh: bool = Query(False, description="是否重新实时抓取场外资讯"),
    use_llm: bool = Query(True, description="是否调用校内大模型执行两阶段语义量化与辩论"),
):
    return await compute_fusion_payload(
        symbol=symbol,
        anchor=anchor,
        lookback_days=lookback_days,
        ctrl_lambda=ctrl_lambda,
        refresh_intel=refresh,
        use_llm=use_llm,
    )


@app.get("/api/fusion/{symbol}/report")
async def download_fusion_report(
    symbol: str,
    fmt: str = Query("md", alias="format", description="md | json"),
    anchor: str = Query("", description="决策基准时点"),
    lookback_days: int = Query(14, ge=3, le=60),
    ctrl_lambda: float = Query(0.35, ge=0.0, le=0.6),
):
    import json as _json

    payload = await compute_fusion_payload(
        symbol=symbol, anchor=anchor, lookback_days=lookback_days, ctrl_lambda=ctrl_lambda
    )
    if payload.get("error"):
        return JSONResponse(payload, status_code=404)

    sym = payload["meta"]["symbol"]
    bar_date = payload["on_market"]["anchor_bar_date"]

    if fmt.lower() == "json":
        metrics_obj = {k: v for k, v in payload.items() if k != "report_markdown"}
        content = _json.dumps(metrics_obj, ensure_ascii=False, indent=2)
        return PlainTextResponse(
            content=content,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="metrics_{sym}_{bar_date}.json"'},
        )

    md_text = payload["report_markdown"]
    return PlainTextResponse(
        content=md_text,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="analysis_{sym}_{bar_date}.md"'},
    )


# ==================== A-SHARE OFF-MARKET INTELLIGENCE APIS ====================

class CrawlRequest(BaseModel):
    query: str
    sources: Optional[List[str]] = None


class SchedulerConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    interval_minutes: Optional[int] = None


class WatchTargetRequest(BaseModel):
    query_key: str
    display_name: Optional[str] = ""
    target_type: Optional[str] = "stock"


@app.get("/api/intel")
async def get_offmarket_intel(
    q: str = Query("300750", description="A股股票代码、公司名称或任意主题关键词"),
    source: str = Query("all", description="all | news | announcement | report | guba | hot"),
    sort: str = Query("relevance", description="relevance | heat | time"),
    refresh: bool = Query(False, description="是否强制实时重抓并入库"),
    limit: int = Query(50, ge=1, le=120),
):
    intel_store.init_db()
    async with httpx.AsyncClient(timeout=6.0, headers=intel_fetcher.HEADERS) as client:
        target = await intel_fetcher.resolve_ashare_target(client, q)

    qk = target["query_key"]
    sym = target["symbol"]
    stored_items = intel_store.query_intel_items(
        query_key=qk, symbol=sym, source_type=source, sort_by=sort, limit=limit
    )

    pipeline_stats: Optional[Dict[str, Any]] = None
    if refresh or not stored_items:
        crawl_res = await intel_fetcher.crawl_offmarket_intel(q)
        saved = intel_store.upsert_intel_items(crawl_res["items"])
        intel_store.record_crawl_job(
            query_key=crawl_res["target"]["query_key"],
            trigger_type="manual_refresh" if refresh else "auto_on_query",
            sources_used=crawl_res["sources_used"],
            raw_count=crawl_res["raw_count"],
            clean_count=crawl_res["clean_count"],
            saved_count=saved["inserted"],
            dedup_dropped=crawl_res["dedup_dropped"],
            duration_ms=crawl_res["duration_ms"],
            status="ok",
            message=f"新增 {saved['inserted']} 条，更新 {saved['updated']} 条",
        )
        target = crawl_res["target"]
        pipeline_stats = {
            "raw_count": crawl_res["raw_count"],
            "clean_count": crawl_res["clean_count"],
            "dedup_dropped": crawl_res["dedup_dropped"],
            "inserted": saved["inserted"],
            "updated": saved["updated"],
            "duration_ms": crawl_res["duration_ms"],
            "sources_used": crawl_res["sources_used"],
            "source_status": crawl_res["source_status"],
        }
        stored_items = intel_store.query_intel_items(
            query_key=target["query_key"],
            symbol=target["symbol"],
            source_type=source,
            sort_by=sort,
            limit=limit,
        )

    all_for_target = intel_store.query_intel_items(
        query_key=target["query_key"], symbol=target["symbol"], source_type="all", sort_by=sort, limit=200
    )
    breakdown: Dict[str, int] = {"all": len(all_for_target), "news": 0, "announcement": 0, "report": 0, "guba": 0, "hot": 0}
    for it in all_for_target:
        st = it.get("source_type", "news")
        breakdown[st] = breakdown.get(st, 0) + 1

    stats = intel_store.get_storage_stats()
    return {
        "target": target,
        "source_filter": source,
        "sort_by": sort,
        "count": len(stored_items),
        "breakdown": breakdown,
        "pipeline_stats": pipeline_stats,
        "storage_total": stats["total_items"],
        "total_dedup_dropped": stats["total_dedup_dropped"],
        "items": stored_items,
    }


@app.post("/api/intel/crawl")
async def trigger_crawl(req: CrawlRequest):
    intel_store.init_db()
    crawl_res = await intel_fetcher.crawl_offmarket_intel(req.query, sources=req.sources)
    saved = intel_store.upsert_intel_items(crawl_res["items"])
    job_id = intel_store.record_crawl_job(
        query_key=crawl_res["target"]["query_key"],
        trigger_type="manual_crawl",
        sources_used=crawl_res["sources_used"],
        raw_count=crawl_res["raw_count"],
        clean_count=crawl_res["clean_count"],
        saved_count=saved["inserted"],
        dedup_dropped=crawl_res["dedup_dropped"],
        duration_ms=crawl_res["duration_ms"],
        status="ok",
        message=f"新增 {saved['inserted']} 条，更新 {saved['updated']} 条",
    )
    return {
        "job_id": job_id,
        "target": crawl_res["target"],
        "raw_count": crawl_res["raw_count"],
        "clean_count": crawl_res["clean_count"],
        "dedup_dropped": crawl_res["dedup_dropped"],
        "inserted": saved["inserted"],
        "updated": saved["updated"],
        "duration_ms": crawl_res["duration_ms"],
        "sources_used": crawl_res["sources_used"],
        "source_status": crawl_res["source_status"],
        "items": crawl_res["items"],
    }


@app.get("/api/intel/hotspots")
async def get_hotspots(
    q: str = Query("", description="可选关键词过滤实时热点"),
    limit: int = Query(24, ge=1, le=60),
    save: bool = Query(True, description="是否将热点入库"),
):
    intel_store.init_db()
    res = await intel_fetcher.fetch_realtime_hotspots(keyword=q, limit=limit)
    saved = {"inserted": 0, "updated": 0}
    if save and res["items"]:
        saved = intel_store.upsert_intel_items(res["items"])
        intel_store.record_crawl_job(
            query_key=q.strip() or "MARKET_HOT",
            trigger_type="hotspot_fetch",
            sources_used=res["sources_used"],
            raw_count=res["raw_count"],
            clean_count=res["clean_count"],
            saved_count=saved["inserted"],
            dedup_dropped=res["dedup_dropped"],
            duration_ms=0,
            status="ok",
            message=f"热点入库：新增 {saved['inserted']} 条",
        )
    res["saved"] = saved
    return res


@app.get("/api/intel/stats")
def get_intel_stats():
    intel_store.init_db()
    stats = intel_store.get_storage_stats()
    return {
        "storage": stats,
        "scheduler": {
            **SCHEDULER_STATE,
            "targets": intel_store.list_watched_targets(),
        },
    }


@app.post("/api/intel/scheduler/config")
def update_scheduler_config(req: SchedulerConfigRequest):
    if req.enabled is not None:
        SCHEDULER_STATE["enabled"] = bool(req.enabled)
    if req.interval_minutes is not None:
        SCHEDULER_STATE["interval_minutes"] = max(1, min(1440, int(req.interval_minutes)))
    return {"status": "ok", "scheduler": SCHEDULER_STATE}


@app.post("/api/intel/scheduler/run-now")
async def run_scheduler_now():
    intel_store.init_db()
    return await run_scheduled_cycle(trigger_type="manual_batch")


@app.post("/api/intel/scheduler/targets")
async def add_scheduler_target(req: WatchTargetRequest):
    intel_store.init_db()
    async with httpx.AsyncClient(timeout=5.0, headers=intel_fetcher.HEADERS) as client:
        resolved = await intel_fetcher.resolve_ashare_target(client, req.query_key)
    qk = resolved["query_key"]
    dn = req.display_name or resolved["stock_name"] or resolved["keyword"]
    ttype = "stock" if resolved["is_stock"] else "keyword"
    added = intel_store.add_watched_target(qk, dn, ttype)
    return {"status": "ok", "target": added, "targets": intel_store.list_watched_targets()}


@app.delete("/api/intel/scheduler/targets/{query_key}")
def delete_scheduler_target(query_key: str):
    intel_store.init_db()
    ok = intel_store.remove_watched_target(query_key)
    return {"status": "ok" if ok else "not_found", "targets": intel_store.list_watched_targets()}


# ==================== FRONTEND & STATIC ASSETS ====================

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
FRONTEND_INDEX = FRONTEND_DIR / "index.html"
FRONTEND_ECHARTS = FRONTEND_DIR / "echarts.min.js"


@app.get("/static/echarts.min.js")
def serve_echarts():
    if FRONTEND_ECHARTS.exists():
        return FileResponse(
            str(FRONTEND_ECHARTS),
            media_type="application/javascript",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return JSONResponse({"error": "echarts.min.js not found"}, status_code=404)


@app.get("/")
def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(str(FRONTEND_INDEX))
    return JSONResponse({"message": "QUANTA Finance API is running. Visit /docs for OpenAPI."})
