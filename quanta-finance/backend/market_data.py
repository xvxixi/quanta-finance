import asyncio
import math
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd

try:
    import akshare as ak  # type: ignore
except Exception:
    ak = None

try:
    from curl_cffi import requests as cffi_requests  # type: ignore
except Exception:
    cffi_requests = None

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
}


async def _em_get_json(url: str, params: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    """Fetch JSON from Eastmoney using curl_cffi Chrome TLS/HTTP2 with retry, falling back to httpx."""
    last_err: Optional[Exception] = None
    if cffi_requests is not None:
        cffi_headers = {"Referer": "https://quote.eastmoney.com/"}
        for attempt in range(3):
            try:
                def _do():
                    r = cffi_requests.get(url, params=params, headers=cffi_headers, impersonate="chrome", timeout=timeout)
                    return r.json()
                return await asyncio.to_thread(_do)
            except Exception as e:
                last_err = e
                await asyncio.sleep(0.2 * (attempt + 1))
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=HEADERS) as client:
            r = await client.get(url, params=params)
            return r.json()
    except Exception as e:
        raise last_err or e

# TTL in-memory cache: key -> (expire_ts, value)
_CACHE: Dict[str, Tuple[float, Any]] = {}


def _cache_get(key: str) -> Optional[Any]:
    item = _CACHE.get(key)
    if not item:
        return None
    exp, val = item
    if time.time() > exp:
        _CACHE.pop(key, None)
        return None
    return val


def _cache_set(key: str, val: Any, ttl: float) -> Any:
    _CACHE[key] = (time.time() + ttl, val)
    return val


# Real A-share sector ETF mapping for "大盘/板块对比"
SECTOR_ETF_MAP: List[Tuple[Tuple[str, ...], str, str]] = [
    (("电池", "锂电", "能源金属", "储能"), "sz159755", "电池板块(电池ETF)"),
    (("新能源车", "汽车", "整车"), "sz159806", "新能源车板块(新能车ETF)"),
    (("半导体", "芯片", "集成电路", "AI芯片"), "sh512480", "半导体板块(半导体ETF)"),
    (("白酒", "酿酒", "食品饮料"), "sh512690", "白酒消费板块(酒ETF)"),
    (("银行", "商业银行"), "sh512800", "银行板块(银行ETF)"),
    (("券商", "证券", "保险", "金融"), "sh512000", "非银金融板块(券商ETF)"),
    (("电力", "公用事业", "煤炭"), "sz159611", "电力公用板块(电力ETF)"),
    (("算力", "通信", "光模块", "服务器", "消费电子", "电子"), "sh515880", "算力通信板块(通信ETF)"),
    (("医药", "医疗", "生物", "创新药"), "sh512010", "医药生物板块(医药ETF)"),
    (("光伏", "风电", "新能源"), "sh515790", "光伏新能源板块(光伏ETF)"),
    (("人工智能", "软件", "计算机", "互联网"), "sz159819", "人工智能板块(AI ETF)"),
    (("军工", "航天", "国防"), "sh512660", "国防军工板块(军工ETF)"),
    (("有色", "黄金", "矿业"), "sh512400", "有色金属板块(有色ETF)"),
]


def resolve_sector_etf(sector_name: str, symbol: str = "") -> Tuple[str, str]:
    s = sector_name or ""
    for keywords, etf_code, label in SECTOR_ETF_MAP:
        if any(k in s for k in keywords):
            return etf_code, label
    # Default fallback by board
    sym = symbol.upper()
    if sym.startswith(("SZ300", "SZ301")):
        return "sz399006", "创业板指"
    if sym.startswith(("SH688", "SH689")):
        return "sh000688", "科创50"
    return "sh000300", "沪深300"


def to_eastmoney_secid(symbol: str) -> Optional[str]:
    s = symbol.strip().upper()
    if s == "SH000001":
        return "1.000001"
    if s == "SH000300":
        return "1.000300"
    if s == "SZ399001":
        return "0.399001"
    if s == "SZ399006":
        return "0.399006"
    if s.startswith("SH") and len(s) == 8 and s[2:].isdigit():
        return f"1.{s[2:]}"
    if s.startswith(("SZ", "BJ")) and len(s) == 8 and s[2:].isdigit():
        return f"0.{s[2:]}"
    return None


def to_tencent_code(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.startswith(("SH", "SZ", "BJ")) and len(s) == 8:
        return s.lower()
    if s.startswith("HK") and len(s) >= 6:
        return f"hk{s[2:].zfill(5)}"
    if s == "HSI":
        return "hkHSI"
    if s == "NDX":
        return "us.NDX"
    if s == "SPX":
        return "us.INX"
    return f"us{s}"


def is_ashare_stock(symbol: str) -> bool:
    s = symbol.strip().upper()
    if s in {"SH000001", "SH000300", "SZ399001", "SZ399006", "SH000688"}:
        return False
    return s.startswith(("SH", "SZ", "BJ")) and len(s) == 8 and s[2:].isdigit()


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "" or v == "-":
            return default
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _round_or_none(v: Any, ndigits: int = 2) -> Optional[float]:
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, ndigits)
    except Exception:
        return None


def _fmt_market_cap(val: float) -> str:
    if val <= 0:
        return "--"
    if val >= 1e12:
        return f"{val / 1e12:.2f}万亿"
    if val >= 1e8:
        return f"{val / 1e8:.1f}亿"
    return f"{val / 1e4:.1f}万"


# ==================== BATCH REAL-TIME QUOTES (TENCENT QT) ====================

async def fetch_batch_realtime_quotes(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch real-time prices for A-shares, HK, US, and indices in one batch request."""
    if not symbols:
        return {}
    cache_key = "batch_qt:" + ",".join(sorted(set(symbols)))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    qq_map = {to_tencent_code(s): s.upper() for s in symbols}
    url = "https://qt.gtimg.cn/q=" + ",".join(qq_map.keys())
    out: Dict[str, Dict[str, Any]] = {}
    try:
        async with httpx.AsyncClient(timeout=6.0, headers=HEADERS) as client:
            r = await client.get(url)
            text = r.content.decode("gbk", errors="ignore")
            for line in text.splitlines():
                if '="' not in line:
                    continue
                head, body = line.split('="', 1)
                qq_code = head.replace("v_", "").strip()
                orig_sym = qq_map.get(qq_code)
                if not orig_sym:
                    continue
                parts = body.rstrip('";').split("~")
                if len(parts) < 35:
                    continue
                price = _safe_float(parts[3])
                prev_close = _safe_float(parts[4], price)
                open_p = _safe_float(parts[5], prev_close)
                if price <= 0:
                    continue
                change = round(price - prev_close, 2)
                change_pct = _safe_float(parts[32], round((change / prev_close) * 100, 2) if prev_close else 0.0)
                high_p = _safe_float(parts[33], max(price, open_p))
                low_p = _safe_float(parts[34], min(price, open_p))
                vol = int(_safe_float(parts[6]))
                is_cn = orig_sym.startswith(("SH", "SZ", "BJ"))

                # Real 5-level order book & fundamentals from Tencent QT (A-shares)
                order_book = None
                amount = 0.0
                turnover_rate = "--"
                pe_ttm: Any = "--"
                pb: Any = "--"
                eps: Any = "--"
                market_cap = "--"
                float_cap = "--"
                volume_ratio: Optional[float] = None
                limit_up_price: Optional[float] = None
                limit_down_price: Optional[float] = None
                quote_time = ""

                if is_cn and len(parts) > 49:
                    bids_raw = [
                        ("买1", _safe_float(parts[9]), int(_safe_float(parts[10]))),
                        ("买2", _safe_float(parts[11]), int(_safe_float(parts[12]))),
                        ("买3", _safe_float(parts[13]), int(_safe_float(parts[14]))),
                        ("买4", _safe_float(parts[15]), int(_safe_float(parts[16]))),
                        ("买5", _safe_float(parts[17]), int(_safe_float(parts[18]))),
                    ]
                    asks_raw = [
                        ("卖5", _safe_float(parts[27]), int(_safe_float(parts[28]))),
                        ("卖4", _safe_float(parts[25]), int(_safe_float(parts[26]))),
                        ("卖3", _safe_float(parts[23]), int(_safe_float(parts[24]))),
                        ("卖2", _safe_float(parts[21]), int(_safe_float(parts[22]))),
                        ("卖1", _safe_float(parts[19]), int(_safe_float(parts[20]))),
                    ]
                    asks = [{"level": lv, "price": round(p, 2), "volume": v} for lv, p, v in asks_raw if p > 0]
                    bids = [{"level": lv, "price": round(p, 2), "volume": v} for lv, p, v in bids_raw if p > 0]
                    if asks or bids:
                        sb = sum(b["volume"] for b in bids)
                        sa = sum(a["volume"] for a in asks)
                        order_book = {
                            "asks": asks,
                            "bids": bids,
                            "bid_ratio": round(((sb - sa) / max(1, sb + sa)) * 100, 2),
                            "diff": sb - sa,
                        }
                    amt_wan = _safe_float(parts[37])
                    amount = round(amt_wan * 1e4, 2) if amt_wan > 0 else 0.0
                    tr = _safe_float(parts[38])
                    if tr > 0:
                        turnover_rate = f"{tr:.2f}%"
                    pe_v = _safe_float(parts[52] if len(parts) > 52 and parts[52] else parts[39])
                    if pe_v != 0:
                        pe_ttm = round(pe_v, 2)
                        if pe_v > 0:
                            eps = round(price / pe_v, 2)
                    pb_v = _safe_float(parts[46])
                    if pb_v != 0:
                        pb = round(pb_v, 2)
                    fc_yi = _safe_float(parts[44])
                    tc_yi = _safe_float(parts[45])
                    if tc_yi > 0:
                        market_cap = _fmt_market_cap(tc_yi * 1e8)
                    if fc_yi > 0:
                        float_cap = _fmt_market_cap(fc_yi * 1e8)
                    lu = _safe_float(parts[47])
                    ld = _safe_float(parts[48])
                    if lu > 0:
                        limit_up_price = round(lu, 2)
                    if ld > 0:
                        limit_down_price = round(ld, 2)
                    vr = _safe_float(parts[49])
                    if vr > 0:
                        volume_ratio = round(vr, 2)
                    qt_raw = parts[30].strip() if len(parts) > 30 else ""
                    if len(qt_raw) == 14 and qt_raw.isdigit():
                        quote_time = f"{qt_raw[:4]}-{qt_raw[4:6]}-{qt_raw[6:8]} {qt_raw[8:10]}:{qt_raw[10:12]}:{qt_raw[12:14]}"
                elif len(parts) > 45:
                    # Real live valuation fields for US & HK from Tencent QT
                    pe_v = _safe_float(parts[39])
                    if pe_v != 0:
                        pe_ttm = round(pe_v, 2)
                        if pe_v > 0:
                            eps = round(price / pe_v, 2)
                    tc_yi = _safe_float(parts[45])
                    if tc_yi > 0:
                        market_cap = _fmt_market_cap(tc_yi * 1e8)
                    qt_raw = parts[30].strip() if len(parts) > 30 else ""
                    if len(qt_raw) >= 16:
                        quote_time = qt_raw.replace("/", "-")

                out[orig_sym] = {
                    "symbol": orig_sym,
                    "name": parts[1].strip() or orig_sym,
                    "price": round(price, 2),
                    "prev_close": round(prev_close, 2),
                    "open": round(open_p, 2),
                    "high": round(high_p, 2),
                    "low": round(low_p, 2),
                    "change": change,
                    "change_pct": round(change_pct, 2),
                    "volume": vol,
                    "amount": amount,
                    "turnover_rate": turnover_rate,
                    "pe_ttm": pe_ttm,
                    "pb": pb,
                    "eps": eps,
                    "market_cap": market_cap,
                    "float_cap": float_cap,
                    "volume_ratio": volume_ratio,
                    "limit_up_price": limit_up_price,
                    "limit_down_price": limit_down_price,
                    "quote_time": quote_time,
                    "order_book": order_book,
                }
    except Exception:
        pass

    if out:
        _cache_set(cache_key, out, ttl=20.0)
    return out


# ==================== REAL-TIME SPOT + 5-LEVEL ORDER BOOK (EASTMONEY) ====================

async def fetch_eastmoney_spot(symbol: str) -> Optional[Dict[str, Any]]:
    secid = to_eastmoney_secid(symbol)
    if not secid:
        return None
    cache_key = f"em_spot:{secid}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    fields = (
        "f43,f44,f45,f46,f47,f48,f50,f57,f58,f60,f116,f117,f162,f167,f168,f170,f169,f127,"
        "f19,f20,f17,f18,f15,f16,f13,f14,f11,f12,"
        "f31,f32,f33,f34,f35,f36,f37,f38,f39,f40"
    )
    try:
        payload = await _em_get_json(
            "https://push2.eastmoney.com/api/qt/stock/get",
            params={"secid": secid, "fields": fields, "invt": 2, "fltt": 2},
            timeout=6.0,
        )
        d = payload.get("data") or {}
        price = _safe_float(d.get("f43"))
        if price <= 0:
            return None

        prev_close = _safe_float(d.get("f60"), price)
        change = _safe_float(d.get("f169"), round(price - prev_close, 2))
        change_pct = _safe_float(d.get("f170"), round((change / prev_close) * 100, 2) if prev_close else 0.0)

        # 5-level order book (asks: 卖5..卖1, bids: 买1..买5)
        asks_raw = [
            ("卖5", _safe_float(d.get("f31")), int(_safe_float(d.get("f32")))),
            ("卖4", _safe_float(d.get("f33")), int(_safe_float(d.get("f34")))),
            ("卖3", _safe_float(d.get("f35")), int(_safe_float(d.get("f36")))),
            ("卖2", _safe_float(d.get("f37")), int(_safe_float(d.get("f38")))),
            ("卖1", _safe_float(d.get("f39")), int(_safe_float(d.get("f40")))),
        ]
        bids_raw = [
            ("买1", _safe_float(d.get("f19")), int(_safe_float(d.get("f20")))),
            ("买2", _safe_float(d.get("f17")), int(_safe_float(d.get("f18")))),
            ("买3", _safe_float(d.get("f15")), int(_safe_float(d.get("f16")))),
            ("买4", _safe_float(d.get("f13")), int(_safe_float(d.get("f14")))),
            ("买5", _safe_float(d.get("f11")), int(_safe_float(d.get("f12")))),
        ]
        asks = [{"level": lv, "price": round(p, 2), "volume": v} for lv, p, v in asks_raw if p > 0]
        bids = [{"level": lv, "price": round(p, 2), "volume": v} for lv, p, v in bids_raw if p > 0]
        sum_bid = sum(b["volume"] for b in bids)
        sum_ask = sum(a["volume"] for a in asks)
        bid_ratio = round(((sum_bid - sum_ask) / max(1, sum_bid + sum_ask)) * 100, 2) if (asks or bids) else 0.0

        pe_val = _safe_float(d.get("f162"))
        pb_val = _safe_float(d.get("f167"))
        turnover = _safe_float(d.get("f168"))
        vol_ratio = _safe_float(d.get("f50"))
        total_cap = _safe_float(d.get("f116"))
        float_cap = _safe_float(d.get("f117"))

        res = {
            "name": str(d.get("f58") or "").strip(),
            "sector": str(d.get("f127") or "").strip(),
            "price": round(price, 2),
            "prev_close": round(prev_close, 2),
            "open": round(_safe_float(d.get("f46"), prev_close), 2),
            "high": round(_safe_float(d.get("f44"), price), 2),
            "low": round(_safe_float(d.get("f45"), price), 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
            "volume": int(_safe_float(d.get("f47"))),  # lots (手)
            "amount": round(_safe_float(d.get("f48")), 2),
            "turnover_rate": f"{turnover:.2f}%" if turnover > 0 else "--",
            "volume_ratio": round(vol_ratio, 2) if vol_ratio > 0 else None,
            "market_cap": _fmt_market_cap(total_cap),
            "float_cap": _fmt_market_cap(float_cap),
            "pe_ttm": round(pe_val, 2) if pe_val != 0 else "--",
            "pb": round(pb_val, 2) if pb_val != 0 else "--",
            "eps": round(price / pe_val, 2) if pe_val > 0 else "--",
            "order_book": {
                "asks": asks,
                "bids": bids,
                "bid_ratio": bid_ratio,
                "diff": sum_bid - sum_ask,
            } if (asks or bids) else None,
        }
        return _cache_set(cache_key, res, ttl=15.0)
    except Exception:
        return None


# ==================== REAL HISTORICAL K-LINE (AKSHARE + TENCENT) ====================

def _fetch_akshare_daily_sync(qq_code: str, days: int) -> Optional[pd.DataFrame]:
    """Use AkShare (Tencent source) to fetch real forward-adjusted A-share daily history."""
    if ak is None or not qq_code.startswith(("sh", "sz", "bj")):
        return None
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=int(days * 1.65) + 30)
    try:
        df = ak.stock_zh_a_hist_tx(
            symbol=qq_code,
            start_date=start_dt.strftime("%Y%m%d"),
            end_date=end_dt.strftime("%Y%m%d"),
            adjust="qfq",
        )
        if df is None or df.empty:
            return None
        df = df.copy()
        df["time"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["high"] = pd.to_numeric(df["high"], errors="coerce")
        df["low"] = pd.to_numeric(df["low"], errors="coerce")
        # AkShare stock_zh_a_hist_tx returns 'volume' in shares (股) and 'amount' in RMB yuan (元).
        # Convert 'volume' to standard A-share lots (手 = 100股) to match Tencent fqkline & spot volume.
        if "volume" in df.columns:
            df["volume"] = (pd.to_numeric(df["volume"], errors="coerce").fillna(0) / 100.0).round(0)
        elif "amount" in df.columns:
            df["volume"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        else:
            df["volume"] = 0
        df = df.dropna(subset=["open", "high", "low", "close"])
        return df[["time", "open", "high", "low", "close", "volume"]].tail(days).reset_index(drop=True)
    except Exception:
        return None


US_NYSE_SYMBOLS = {
    "TSM", "BABA", "JPM", "V", "MA", "WMT", "KO", "DIS", "BA", "ORCL", "CRM",
    "NKE", "XOM", "CVX", "UNH", "LLY", "UBER", "NIO", "XPEV", "IBM", "GS", "BAC", "BRK.B",
}


def _us_kline_candidates(qq_code: str, symbol: str) -> List[str]:
    """Build Tencent usfqkline candidate codes with exchange suffix (.OQ / .N)."""
    if qq_code in ("us.NDX", "us.INX") or "." in qq_code[2:]:
        return [qq_code]
    sym_u = symbol.strip().upper()
    if sym_u in US_NYSE_SYMBOLS:
        return [f"{qq_code}.N", f"{qq_code}.OQ", qq_code]
    return [f"{qq_code}.OQ", f"{qq_code}.N", qq_code]


async def fetch_kline_df(symbol: str, freq: str = "day", limit: int = 260) -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch real OHLCV DataFrame (AkShare primary for A-share daily, Tencent usfqkline for US, fqkline for A-share/HK/index)."""
    qq_code = to_tencent_code(symbol)
    cache_key = f"kline:{qq_code}:{freq}:{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    # 1. Try AkShare for A-share daily K-lines
    if freq == "day" and is_ashare_stock(symbol) and ak is not None:
        try:
            df_ak = await asyncio.wait_for(
                asyncio.to_thread(_fetch_akshare_daily_sync, qq_code, limit),
                timeout=6.0,
            )
            if df_ak is not None and len(df_ak) >= 10:
                return _cache_set(cache_key, (df_ak, "akshare"), ttl=120.0)
        except Exception:
            pass

    # 2. Tencent K-line: use dedicated `usfqkline/get` with exchange suffix (.OQ / .N) for US stocks/indices
    is_us = qq_code.startswith("us")
    endpoint = (
        "https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get"
        if is_us
        else "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    )
    candidates = _us_kline_candidates(qq_code, symbol) if is_us else [qq_code]

    try:
        async with httpx.AsyncClient(timeout=8.0, headers=HEADERS) as client:
            for cand in candidates:
                param_str = f"{cand},{freq},,,{limit},qfq"
                try:
                    r = await client.get(endpoint, params={"param": param_str})
                    node = (r.json().get("data") or {}).get(cand) or {}
                    rows = node.get(f"qfq{freq}") or node.get(freq) or []
                    if len(rows) >= 5:
                        records = []
                        for row in rows:
                            if len(row) < 6:
                                continue
                            records.append(
                                {
                                    "time": str(row[0]),
                                    "open": _safe_float(row[1]),
                                    "close": _safe_float(row[2]),
                                    "high": _safe_float(row[3]),
                                    "low": _safe_float(row[4]),
                                    "volume": _safe_float(row[5]),
                                }
                            )
                        df = pd.DataFrame(records)
                        if not df.empty:
                            df = df[df["close"] > 0].tail(limit).reset_index(drop=True)
                            if len(df) >= 5:
                                return _cache_set(cache_key, (df, "tencent_us" if is_us else "tencent"), ttl=120.0)
                except Exception:
                    continue
    except Exception:
        pass

    return None, "none"


# ==================== REAL INTRADAY 1-MIN TRENDS (EASTMONEY + TENCENT) ====================

async def fetch_intraday_series(symbol: str, ndays: int = 1) -> Optional[Dict[str, Any]]:
    """Fetch real 1-minute intraday bars with VWAP (分时均价) and volume."""
    secid = to_eastmoney_secid(symbol)
    cache_key = f"intraday:{symbol.upper()}:{ndays}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    if secid:
        try:
            payload = await _em_get_json(
                "https://push2his.eastmoney.com/api/qt/stock/trends2/get",
                params={
                    "secid": secid,
                    "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                    "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                    "ndays": ndays,
                },
                timeout=7.0,
            )
            data = payload.get("data") or {}
            trends = data.get("trends") or []
            if trends:
                pre_close = _safe_float(data.get("preClose"))
                series = []
                for row in trends:
                    parts = str(row).split(",")
                    if len(parts) < 8:
                        continue
                    t_full = parts[0]
                    t_label = t_full[11:16] if ndays == 1 and len(t_full) >= 16 else t_full[5:16]
                    o, c, h, l = _safe_float(parts[1]), _safe_float(parts[2]), _safe_float(parts[3]), _safe_float(parts[4])
                    v = int(_safe_float(parts[5]))
                    amt = _safe_float(parts[6])
                    avg = _safe_float(parts[7], c)
                    pct = round(((c - pre_close) / pre_close) * 100, 2) if pre_close else 0.0
                    series.append(
                        {
                            "time": t_label,
                            "full_time": t_full,
                            "open": round(o, 2),
                            "high": round(h, 2),
                            "low": round(l, 2),
                            "close": round(c, 2),
                            "avg_price": round(avg, 2),
                            "volume": v,
                            "amount": round(amt, 2),
                            "change_pct": pct,
                        }
                    )
                if series:
                    # Compute intraday abnormal volume spikes (vol >= 3.0x rolling 10-min avg)
                    vols = pd.Series([s["volume"] for s in series], dtype=float)
                    vma10 = vols.rolling(10, min_periods=3).mean().shift(1)
                    anomalies = []
                    for i, bar in enumerate(series):
                        avg_v = vma10.iloc[i]
                        if pd.notna(avg_v) and avg_v > 0 and bar["volume"] >= avg_v * 3.0 and i >= 5:
                            bar["vol_ratio"] = round(bar["volume"] / avg_v, 2)
                            if len(anomalies) < 8:
                                anomalies.append(
                                    {
                                        "index": i,
                                        "time": bar["time"],
                                        "price": bar["close"],
                                        "type": "vol_surge",
                                        "label": "放量",
                                        "detail": f"分钟成交量达前10分钟均量的 {bar['vol_ratio']:.1f} 倍",
                                    }
                                )
                    res = {
                        "pre_close": round(pre_close, 2) if pre_close else series[0]["open"],
                        "series": series,
                        "anomalies": anomalies,
                        "source": "eastmoney_intraday",
                    }
                    return _cache_set(cache_key, res, ttl=25.0)
        except Exception:
            pass

    # Fallback: Tencent minute query (1-day; uses UsMinute/query for US stocks/indices)
    if ndays == 1:
        qq_code = to_tencent_code(symbol)
        is_us = qq_code.startswith("us")
        min_endpoint = (
            "https://web.ifzq.gtimg.cn/appstock/app/UsMinute/query"
            if is_us
            else "https://web.ifzq.gtimg.cn/appstock/app/minute/query"
        )
        cands = _us_kline_candidates(qq_code, symbol) if is_us else [qq_code]
        try:
            async with httpx.AsyncClient(timeout=7.0, headers=HEADERS) as client:
                for cand in cands:
                    r = await client.get(min_endpoint, params={"code": cand})
                    node = (r.json().get("data") or {}).get(cand) or {}
                    rows = (node.get("data") or {}).get("data") or []
                    qt = (node.get("qt") or {}).get(cand) or []
                    pre_close = _safe_float(qt[4]) if len(qt) > 4 else 0.0
                    series = []
                    prev_cum_vol = 0
                    cum_amt = 0.0
                    for row in rows:
                        parts = str(row).split()
                        if len(parts) < 3:
                            continue
                        hhmm = parts[0]
                        p = _safe_float(parts[1])
                        if p <= 0:
                            continue
                        t_label = f"{hhmm[:2]}:{hhmm[2:]}" if len(hhmm) == 4 else hhmm
                        cum_v = int(_safe_float(parts[2]))
                        bar_v = max(0, cum_v - prev_cum_vol)
                        prev_cum_vol = cum_v
                        vol_mult = 1.0 if is_us else 100.0
                        amt = _safe_float(parts[3]) if len(parts) > 3 else (cum_amt + bar_v * p * vol_mult)
                        cum_amt = amt
                        avg_p = (amt / (cum_v * vol_mult)) if cum_v > 0 and amt > 0 else p
                        pct = round(((p - pre_close) / pre_close) * 100, 2) if pre_close else 0.0
                        series.append(
                            {
                                "time": t_label,
                                "open": round(p, 2),
                                "high": round(p, 2),
                                "low": round(p, 2),
                                "close": round(p, 2),
                                "avg_price": round(avg_p, 2),
                                "volume": bar_v,
                                "amount": round(amt, 2),
                                "change_pct": pct,
                            }
                        )
                    if len(series) >= 2:
                        res = {
                            "pre_close": round(pre_close, 2) if pre_close else series[0]["open"],
                            "series": series,
                            "anomalies": [],
                            "source": "tencent_us_intraday" if is_us else "tencent_intraday",
                        }
                        return _cache_set(cache_key, res, ttl=25.0)
        except Exception:
            pass
    return None


# ==================== REAL TICK-BY-TICK TRADES (EASTMONEY DETAILS) ====================

async def fetch_recent_trades(symbol: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Fetch real exchange tick-by-tick trade details for A-share stocks."""
    if not is_ashare_stock(symbol):
        return []
    secid = to_eastmoney_secid(symbol)
    if not secid:
        return []
    cache_key = f"trades:{secid}:{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        payload = await _em_get_json(
            "https://push2.eastmoney.com/api/qt/stock/details/get",
            params={
                "secid": secid,
                "fields1": "f1,f2,f3,f4",
                "fields2": "f51,f52,f53,f54,f55",
                "pos": -max(limit, 12),
            },
            timeout=6.0,
        )
        rows = (payload.get("data") or {}).get("details") or []
        trades: List[Dict[str, Any]] = []
        for raw in reversed(rows[-limit:]):
            p = str(raw).split(",")
            if len(p) < 5:
                continue
            side_code = p[4].strip()
            # Eastmoney: 2 = Buy (外盘 B), 1 = Sell (内盘 S), 4 = Neutral
            side = "B" if side_code == "2" else ("S" if side_code == "1" else "M")
            trades.append(
                {
                    "time": p[0].strip(),
                    "price": round(_safe_float(p[1]), 2),
                    "volume": int(_safe_float(p[2])),
                    "side": side,
                }
            )
        if trades:
            return _cache_set(cache_key, trades, ttl=20.0)
    except Exception:
        pass
    return []


# ==================== QUANTITATIVE TECHNICAL INDICATOR ENGINE ====================

def _limit_threshold(symbol: str, name: str = "") -> float:
    """Return A-share daily price-limit threshold (%) by exchange/board."""
    if "ST" in (name or "").upper():
        return 4.8
    s = symbol.upper()
    if s.startswith(("SZ300", "SZ301", "SH688", "SH689")):
        return 19.5
    if s.startswith("BJ"):
        return 29.5
    return 9.8


def compute_quant_indicators(
    df: pd.DataFrame,
    symbol: str,
    stock_name: str = "",
    display_bars: int = 90,
    is_daily: bool = True,
) -> Dict[str, Any]:
    """Compute MA, BOLL, MACD, RSI, KDJ, volume ratio, and limit-up/down & volume-surge anomalies."""
    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    vol = d["volume"].astype(float)

    # 1. Moving Averages (MA5/10/20/60)
    for w in (5, 10, 20, 60):
        d[f"ma{w}"] = close.rolling(w, min_periods=w).mean()

    # 2. Bollinger Bands (20, 2)
    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std(ddof=0)
    d["boll_mid"] = mid
    d["boll_upper"] = mid + 2.0 * std
    d["boll_lower"] = mid - 2.0 * std

    # 3. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_hist = (dif - dea) * 2.0
    d["dif"] = dif
    d["dea"] = dea
    d["macd"] = macd_hist

    # 4. RSI (6, 12, 24)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    for w in (6, 12, 24):
        avg_gain = gain.ewm(alpha=1.0 / w, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / w, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        d[f"rsi{w}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # 5. KDJ (9, 3, 3)
    low9 = low.rolling(9, min_periods=1).min()
    high9 = high.rolling(9, min_periods=1).max()
    rsv = ((close - low9) / (high9 - low9).replace(0, np.nan) * 100.0).fillna(50.0)
    k_vals = np.zeros(len(d))
    d_vals = np.zeros(len(d))
    k_prev, d_prev = 50.0, 50.0
    for i, r in enumerate(rsv.values):
        k_prev = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * r
        d_prev = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_prev
        k_vals[i] = k_prev
        d_vals[i] = d_prev
    d["kdj_k"] = k_vals
    d["kdj_d"] = d_vals
    d["kdj_j"] = 3.0 * k_vals - 2.0 * d_vals

    # 6. Daily change % & Volume MA / Ratio
    d["prev_close"] = close.shift(1).fillna(d["open"])
    d["change_pct"] = ((close - d["prev_close"]) / d["prev_close"].replace(0, np.nan) * 100.0).fillna(0.0)
    d["vol_ma5"] = vol.rolling(5, min_periods=3).mean()
    d["vol_ma10"] = vol.rolling(10, min_periods=5).mean()
    prev_vma5 = vol.rolling(5, min_periods=3).mean().shift(1)
    d["vol_ratio"] = (vol / prev_vma5.replace(0, np.nan)).fillna(1.0)

    # Slice to requested display window AFTER indicators are fully warmed up
    view = d.tail(display_bars).reset_index(drop=True)
    lim_th = _limit_threshold(symbol, stock_name)

    series: List[Dict[str, Any]] = []
    anomalies: List[Dict[str, Any]] = []

    for idx, row in view.iterrows():
        pct = float(row["change_pct"])
        vr = float(row["vol_ratio"])
        flags: List[str] = []

        if is_daily and is_ashare_stock(symbol):
            if pct >= lim_th:
                flags.append("limit_up")
                anomalies.append(
                    {
                        "index": int(idx),
                        "time": str(row["time"]),
                        "price": round(float(row["high"]), 2),
                        "close": round(float(row["close"]), 2),
                        "change_pct": round(pct, 2),
                        "vol_ratio": round(vr, 2),
                        "type": "limit_up",
                        "label": "涨停",
                        "detail": f"涨幅 +{pct:.2f}%，触发涨停标记",
                    }
                )
            elif pct <= -lim_th:
                flags.append("limit_down")
                anomalies.append(
                    {
                        "index": int(idx),
                        "time": str(row["time"]),
                        "price": round(float(row["low"]), 2),
                        "close": round(float(row["close"]), 2),
                        "change_pct": round(pct, 2),
                        "vol_ratio": round(vr, 2),
                        "type": "limit_down",
                        "label": "跌停",
                        "detail": f"跌幅 {pct:.2f}%，触发跌停标记",
                    }
                )

        if vr >= 2.0 and float(row["volume"]) > 0:
            flags.append("vol_surge")
            if not any(f in ("limit_up", "limit_down") for f in flags):
                anomalies.append(
                    {
                        "index": int(idx),
                        "time": str(row["time"]),
                        "price": round(float(row["high"]), 2),
                        "close": round(float(row["close"]), 2),
                        "change_pct": round(pct, 2),
                        "vol_ratio": round(vr, 2),
                        "type": "vol_surge",
                        "label": "放量",
                        "detail": f"成交量达5日均量 {vr:.2f} 倍（涨跌 {pct:+.2f}%）",
                    }
                )

        series.append(
            {
                "time": str(row["time"]),
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
                "volume": int(float(row["volume"])),
                "change_pct": round(pct, 2),
                "vol_ratio": round(vr, 2),
                "ma5": _round_or_none(row["ma5"]),
                "ma10": _round_or_none(row["ma10"]),
                "ma20": _round_or_none(row["ma20"]),
                "ma60": _round_or_none(row["ma60"]),
                "boll_upper": _round_or_none(row["boll_upper"]),
                "boll_mid": _round_or_none(row["boll_mid"]),
                "boll_lower": _round_or_none(row["boll_lower"]),
                "dif": _round_or_none(row["dif"], 3),
                "dea": _round_or_none(row["dea"], 3),
                "macd": _round_or_none(row["macd"], 3),
                "rsi6": _round_or_none(row["rsi6"], 1),
                "rsi12": _round_or_none(row["rsi12"], 1),
                "rsi24": _round_or_none(row["rsi24"], 1),
                "kdj_k": _round_or_none(row["kdj_k"], 1),
                "kdj_d": _round_or_none(row["kdj_d"], 1),
                "kdj_j": _round_or_none(row["kdj_j"], 1),
                "vol_ma5": _round_or_none(row["vol_ma5"], 0),
                "vol_ma10": _round_or_none(row["vol_ma10"], 0),
                "flags": flags,
            }
        )

    # Quantitative technical summary signals for latest bar
    last = series[-1] if series else {}
    prev = series[-2] if len(series) >= 2 else last
    ma_trend = "均线粘合"
    if last.get("ma5") and last.get("ma10") and last.get("ma20"):
        if last["ma5"] > last["ma10"] > last["ma20"]:
            ma_trend = "多头排列"
        elif last["ma5"] < last["ma10"] < last["ma20"]:
            ma_trend = "空头排列"
        elif last["close"] >= last["ma20"]:
            ma_trend = "站稳20日线"
        else:
            ma_trend = "20日线下方"

    macd_sig = "中性震荡"
    if last.get("dif") is not None and last.get("dea") is not None:
        if prev.get("dif") is not None and prev.get("dea") is not None:
            if prev["dif"] <= prev["dea"] and last["dif"] > last["dea"]:
                macd_sig = "MACD 金叉"
            elif prev["dif"] >= prev["dea"] and last["dif"] < last["dea"]:
                macd_sig = "MACD 死叉"
            elif last["macd"] is not None and last["macd"] > 0:
                macd_sig = "红柱多头区间"
            else:
                macd_sig = "绿柱空头区间"

    rsi6 = last.get("rsi6")
    rsi_sig = "中性"
    if rsi6 is not None:
        if rsi6 >= 75:
            rsi_sig = f"超买 ({rsi6:.1f})"
        elif rsi6 <= 25:
            rsi_sig = f"超卖 ({rsi6:.1f})"
        else:
            rsi_sig = f"常规 ({rsi6:.1f})"

    # Risk stats on full available history (up to 250 bars)
    ret = close.pct_change().dropna()
    ann_vol = round(float(ret.std() * math.sqrt(252) * 100), 2) if len(ret) > 5 else 0.0
    cum_max = view["close"].cummax()
    dd = ((view["close"] - cum_max) / cum_max * 100.0)
    max_dd = round(float(dd.min()), 2) if len(dd) else 0.0

    week52_high = round(float(d["high"].tail(250).max()), 2)
    week52_low = round(float(d["low"].tail(250).min()), 2)

    quant_summary = {
        "ma_trend": ma_trend,
        "macd_signal": macd_sig,
        "rsi_signal": rsi_sig,
        "rsi6": last.get("rsi6"),
        "rsi12": last.get("rsi12"),
        "dif": last.get("dif"),
        "dea": last.get("dea"),
        "macd": last.get("macd"),
        "boll_upper": last.get("boll_upper"),
        "boll_mid": last.get("boll_mid"),
        "boll_lower": last.get("boll_lower"),
        "vol_ratio": last.get("vol_ratio"),
        "ann_volatility": f"{ann_vol:.2f}%",
        "max_drawdown": f"{max_dd:.2f}%",
        "limit_up_count": sum(1 for a in anomalies if a["type"] == "limit_up"),
        "limit_down_count": sum(1 for a in anomalies if a["type"] == "limit_down"),
        "vol_surge_count": sum(1 for a in anomalies if a["type"] == "vol_surge"),
    }

    return {
        "series": series,
        "anomalies": anomalies,
        "quant_summary": quant_summary,
        "week52_high": week52_high,
        "week52_low": week52_low,
        "week52_bars_used": int(min(250, len(d))),
    }


# ==================== REAL CAPITAL FLOW (20-DAY + INTRADAY) ====================

async def fetch_capital_flow(symbol: str, days: int = 20) -> Dict[str, Any]:
    """Fetch real Eastmoney daily (20d) & intraday minute capital flows."""
    secid = to_eastmoney_secid(symbol)
    if not secid:
        return {"supported": False, "symbol": symbol, "daily": [], "intraday": [], "summary": {}}

    cache_key = f"fflow:{secid}:{days}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    daily: List[Dict[str, Any]] = []
    intraday: List[Dict[str, Any]] = []

    async def _day():
        payload = await _em_get_json(
            "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
            params={
                "secid": secid,
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65",
                "lmt": days,
            },
            timeout=8.0,
        )
        kl = (payload.get("data") or {}).get("klines") or []
        rows = []
        for item in kl:
            p = str(item).split(",")
            if len(p) < 13:
                continue
            rows.append(
                {
                    "date": p[0],
                    "main_net": round(_safe_float(p[1]) / 1e4, 2),     # 万元
                    "small_net": round(_safe_float(p[2]) / 1e4, 2),
                    "medium_net": round(_safe_float(p[3]) / 1e4, 2),
                    "large_net": round(_safe_float(p[4]) / 1e4, 2),
                    "super_net": round(_safe_float(p[5]) / 1e4, 2),
                    "main_pct": round(_safe_float(p[6]), 2),
                    "small_pct": round(_safe_float(p[7]), 2),
                    "medium_pct": round(_safe_float(p[8]), 2),
                    "large_pct": round(_safe_float(p[9]), 2),
                    "super_pct": round(_safe_float(p[10]), 2),
                    "close": round(_safe_float(p[11]), 2),
                    "change_pct": round(_safe_float(p[12]), 2),
                }
            )
        return rows

    async def _intra():
        payload = await _em_get_json(
            "https://push2.eastmoney.com/api/qt/stock/fflow/kline/get",
            params={
                "secid": secid,
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56",
                "klt": 1,
                "lmt": 0,
            },
            timeout=8.0,
        )
        kl = (payload.get("data") or {}).get("klines") or []
        rows = []
        for item in kl:
            p = str(item).split(",")
            if len(p) < 6:
                continue
            t_str = p[0][11:16] if len(p[0]) >= 16 else p[0]
            rows.append(
                {
                    "time": t_str,
                    "main_net": round(_safe_float(p[1]) / 1e4, 2),
                    "small_net": round(_safe_float(p[2]) / 1e4, 2),
                    "medium_net": round(_safe_float(p[3]) / 1e4, 2),
                    "large_net": round(_safe_float(p[4]) / 1e4, 2),
                    "super_net": round(_safe_float(p[5]) / 1e4, 2),
                }
            )
        return rows

    async def _day_sina():
        qq_code = to_tencent_code(symbol)
        if not qq_code.startswith(("sh", "sz", "bj")):
            return []
        async with httpx.AsyncClient(timeout=8.0, headers={**HEADERS, "Referer": "https://finance.sina.com.cn/"}) as client:
            r = await client.get(
                "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_lscjfb",
                params={"page": 1, "num": days, "sort": "opendate", "asc": 0, "daima": qq_code},
            )
            arr = r.json()
            if not isinstance(arr, list):
                return []
        rows = []
        for item in reversed(arr):
            if not isinstance(item, dict) or not item.get("opendate"):
                continue
            r0_net = _safe_float(item.get("r0_net"))
            r1_net = _safe_float(item.get("r1_net"))
            r2_net = _safe_float(item.get("r2_net"))
            r3_net = _safe_float(item.get("r3_net"))
            main_net_yuan = r0_net + r1_net
            total_amt = _safe_float(item.get("r0")) + _safe_float(item.get("r1")) + _safe_float(item.get("r2")) + _safe_float(item.get("r3"))
            main_pct = (main_net_yuan / total_amt * 100.0) if total_amt > 0 else (_safe_float(item.get("ratioamount")) * 100.0)
            rows.append(
                {
                    "date": str(item["opendate"]),
                    "main_net": round(main_net_yuan / 1e4, 2),
                    "small_net": round(r3_net / 1e4, 2),
                    "medium_net": round(r2_net / 1e4, 2),
                    "large_net": round(r1_net / 1e4, 2),
                    "super_net": round(r0_net / 1e4, 2),
                    "main_pct": round(main_pct, 2),
                    "small_pct": round((r3_net / total_amt * 100.0) if total_amt > 0 else 0.0, 2),
                    "medium_pct": round((r2_net / total_amt * 100.0) if total_amt > 0 else 0.0, 2),
                    "large_pct": round((r1_net / total_amt * 100.0) if total_amt > 0 else 0.0, 2),
                    "super_pct": round((r0_net / total_amt * 100.0) if total_amt > 0 else 0.0, 2),
                    "close": round(_safe_float(item.get("trade")), 2),
                    "change_pct": round(_safe_float(item.get("changeratio")) * 100.0, 2),
                }
            )
        return rows

    # Try Eastmoney daily once, fall back immediately to real Sina Finance 20-day capital flow
    daily_source = ""
    try:
        daily = await _day()
        if daily:
            daily_source = "eastmoney_fflow"
    except Exception:
        daily = []
    if not daily:
        try:
            daily = await _day_sina()
            if daily:
                daily_source = "sina_moneyflow"
        except Exception:
            daily = []

    await asyncio.sleep(0.12)
    try:
        intraday = await _intra()
    except Exception:
        intraday = []

    latest = daily[-1] if daily else (intraday[-1] if intraday else {})
    net_5d = round(sum(x["main_net"] for x in daily[-5:]), 2) if daily else (latest.get("main_net", 0.0) if latest else 0.0)
    net_20d = round(sum(x["main_net"] for x in daily), 2) if daily else (latest.get("main_net", 0.0) if latest else 0.0)
    inflow_days = sum(1 for x in daily if x["main_net"] > 0)

    out = {
        "supported": True,
        "symbol": symbol.upper(),
        "source": daily_source or ("eastmoney_intraday_only" if intraday else "unavailable"),
        "formula_note": "主力净流入 = 超大单 + 大单（东财与新浪分单统计口径存在差异，已显式标注实际数据源）",
        "unit": "万元",
        "daily": daily,
        "intraday": intraday,
        "summary": {
            "latest_date": latest.get("date") or ("今日分时" if intraday else ""),
            "today_main_net": latest.get("main_net", 0.0),
            "today_main_pct": latest.get("main_pct", 0.0),
            "today_super_net": latest.get("super_net", 0.0),
            "today_large_net": latest.get("large_net", 0.0),
            "today_medium_net": latest.get("medium_net", 0.0),
            "today_small_net": latest.get("small_net", 0.0),
            "net_5d": net_5d,
            "net_20d": net_20d,
            "inflow_days_20d": inflow_days,
        },
    }
    ttl = 60.0 if daily else 5.0
    return _cache_set(cache_key, out, ttl=ttl)


# ==================== REAL BENCHMARK & SECTOR COMPARISON ====================

async def fetch_benchmark_comparison(
    symbol: str,
    stock_name: str,
    sector: str,
    period: str = "3M",
) -> Dict[str, Any]:
    """Compare stock normalized cumulative return (%) against SSE, CSI300, and Sector ETF."""
    bars_map = {"1M": 22, "3M": 66, "6M": 130, "1Y": 245}
    n_bars = bars_map.get(period.upper(), 66)
    etf_code, etf_label = resolve_sector_etf(sector, symbol)

    cache_key = f"compare:{symbol.upper()}:{etf_code}:{n_bars}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    res = await asyncio.gather(
        fetch_kline_df(symbol, "day", n_bars + 10),
        fetch_kline_df("SH000001", "day", n_bars + 10),
        fetch_kline_df("SH000300", "day", n_bars + 10),
        fetch_kline_df(etf_code.upper(), "day", n_bars + 10),
        return_exceptions=True,
    )

    def _df_of(idx: int) -> Optional[pd.DataFrame]:
        if isinstance(res[idx], tuple) and res[idx][0] is not None and not res[idx][0].empty:
            return res[idx][0][["time", "close"]].drop_duplicates(subset=["time"]).set_index("time")
        return None

    df_stock = _df_of(0)
    df_sh = _df_of(1)
    df_hs300 = _df_of(2)
    df_sector = _df_of(3)

    if df_stock is None or len(df_stock) < 5:
        return {"supported": False, "symbol": symbol, "dates": [], "series": [], "metrics": {}}

    merged = pd.DataFrame({"stock": df_stock["close"]})
    if df_sh is not None:
        merged["sh"] = df_sh["close"]
    if df_hs300 is not None:
        merged["hs300"] = df_hs300["close"]
    if df_sector is not None and etf_code.upper() not in {"SH000001", "SH000300"}:
        merged["sector"] = df_sector["close"]

    merged = merged.ffill().dropna().tail(n_bars)
    if len(merged) < 3:
        return {"supported": False, "symbol": symbol, "dates": [], "series": [], "metrics": {}}

    dates = list(merged.index)

    def _norm_pct(col: str) -> List[float]:
        s = merged[col].astype(float)
        base = float(s.iloc[0])
        return [round(((float(x) - base) / base) * 100.0, 2) if base else 0.0 for x in s]

    stock_pct = _norm_pct("stock")
    series_out = [{"key": "stock", "name": f"{stock_name}({symbol})", "data": stock_pct}]

    sh_pct = _norm_pct("sh") if "sh" in merged.columns else []
    hs300_pct = _norm_pct("hs300") if "hs300" in merged.columns else []
    sector_pct = _norm_pct("sector") if "sector" in merged.columns else []

    if sector_pct:
        series_out.append({"key": "sector", "name": etf_label, "data": sector_pct})
    if hs300_pct:
        series_out.append({"key": "hs300", "name": "沪深300", "data": hs300_pct})
    if sh_pct:
        series_out.append({"key": "sh", "name": "上证指数", "data": sh_pct})

    # Quantitative alpha, beta, correlation, max drawdown
    stock_ret = stock_pct[-1]
    hs300_ret = hs300_pct[-1] if hs300_pct else (sh_pct[-1] if sh_pct else 0.0)
    sector_ret = sector_pct[-1] if sector_pct else hs300_ret

    beta = None
    corr = None
    if "hs300" in merged.columns and len(merged) >= 10:
        r_s = merged["stock"].pct_change().dropna()
        r_m = merged["hs300"].pct_change().dropna()
        if len(r_s) >= 8 and r_m.var() > 0:
            cov = float(np.cov(r_s, r_m)[0, 1])
            beta = round(cov / float(r_m.var()), 2)
            corr = round(float(np.corrcoef(r_s, r_m)[0, 1]), 2)

    s_close = merged["stock"].astype(float)
    max_dd = round(float(((s_close - s_close.cummax()) / s_close.cummax() * 100.0).min()), 2)
    ann_vol = round(float(s_close.pct_change().dropna().std() * math.sqrt(252) * 100.0), 2)

    out = {
        "supported": True,
        "symbol": symbol.upper(),
        "period": period.upper(),
        "sector_benchmark": etf_label,
        "dates": dates,
        "series": series_out,
        "metrics": {
            "stock_return": stock_ret,
            "market_return": hs300_ret,
            "sector_return": sector_ret,
            "alpha_vs_market": round(stock_ret - hs300_ret, 2),
            "alpha_vs_sector": round(stock_ret - sector_ret, 2),
            "beta": beta if beta is not None else "--",
            "correlation": corr if corr is not None else "--",
            "max_drawdown": max_dd,
            "ann_volatility": ann_vol,
        },
    }
    return _cache_set(cache_key, out, ttl=120.0)
