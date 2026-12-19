import asyncio
import hashlib
import html
import json
import math
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.eastmoney.com/",
}

# Common A-share quick map (fallback when suggest API is unreachable)
KNOWN_ASHARES: Dict[str, str] = {
    "600519": "贵州茅台",
    "300750": "宁德时代",
    "002594": "比亚迪",
    "601318": "中国平安",
    "600036": "招商银行",
    "688981": "中芯国际",
    "000858": "五粮液",
    "300059": "东方财富",
    "601138": "工业富联",
    "600900": "长江电力",
    "000001": "平安银行",
    "600000": "浦发银行",
    "601899": "紫金矿业",
    "000333": "美的集团",
    "600276": "恒瑞医药",
    "603259": "药明康德",
    "002475": "立讯精密",
    "601012": "隆基绿能",
    "688256": "寒武纪",
    "300308": "中际旭创",
}

NOISE_PATTERNS = [
    (re.compile(r"（\s*文章来源[：:][^）]{1,40}）"), "去除文章来源尾注"),
    (re.compile(r"\(\s*原标题[：:][^\)]{1,80}\)"), "去除原标题噪声"),
    (re.compile(r"（\s*原标题[：:][^）]{1,80}）"), "去除原标题噪声"),
    (re.compile(r"责任编辑[：:]\s*\S+"), "去除责任编辑尾注"),
    (re.compile(r"【\s*免责声明\s*】.*$"), "去除免责声明"),
    (re.compile(r"免责声明[：:].*$"), "去除免责声明"),
    (re.compile(r"点击查看(原文|详情|公告|研报)[\s>»]*"), "去除导流提示"),
    (re.compile(r"^\s*(来源|转自)[：:]\s*[\u4e00-\u9fa5A-Za-z0-9·\-]{2,20}\s*[|｜\-—]?\s*"), "去除来源前缀"),
]

HOT_TOPIC_SEEDS = [
    "人工智能", "算力", "半导体", "人形机器人", "固态电池", "低空经济",
    "新能源汽车", "白酒", "医药", "创新药", "消费电子", "光伏", "黄金",
    "高股息", "央企改革", "并购重组", "跨境电商", "鸿蒙", "量子计算", "商业航天",
    "银行", "券商", "中特估", "出海", "数据要素", "大模型", "芯片", "储能",
]


def _normalize_ashare_code(raw: str) -> Optional[Tuple[str, str]]:
    """Return (code6, prefixed_symbol) if raw looks like an A-share code."""
    s = raw.strip().upper()
    m = re.fullmatch(r"(?:SH|SZ|BJ)?(\d{6})(?:\.(?:SH|SZ|BJ))?", s)
    if not m:
        return None
    code6 = m.group(1)
    if code6.startswith(("6", "9")):
        prefix = "SH"
    elif code6.startswith(("0", "3")):
        prefix = "SZ"
    else:
        prefix = "BJ"
    return code6, f"{prefix}{code6}"


async def resolve_ashare_target(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    """Resolve user input (code, company name, or topic keyword) via live Eastmoney Suggest API."""
    q = query.strip()
    if not q:
        return {
            "query_key": "300750",
            "code6": "300750",
            "symbol": "SZ300750",
            "stock_name": "宁德时代",
            "is_stock": True,
            "keyword": "宁德时代",
        }

    code_info = _normalize_ashare_code(q)
    if code_info:
        code6, symbol = code_info
        name = KNOWN_ASHARES.get(code6, "")
        if not name:
            try:
                r = await client.get(
                    "https://searchapi.eastmoney.com/api/suggest/get",
                    params={
                        "input": code6,
                        "type": 14,
                        "token": "D43BF722C8E33BDC906FB84D85E326E8",
                        "count": 5,
                    },
                )
                data = r.json().get("QuotationCodeTable", {}).get("Data") or []
                for row in data:
                    if row.get("Code") == code6:
                        name = row.get("Name") or ""
                        break
            except Exception:
                pass
        return {
            "query_key": code6,
            "code6": code6,
            "symbol": symbol,
            "stock_name": name or symbol,
            "is_stock": True,
            "keyword": name or code6,
        }

    # Check if query matches a known A-share name directly
    for c6, cname in KNOWN_ASHARES.items():
        if q == cname or q.lower() == cname.lower():
            prefix = "SH" if c6.startswith(("6", "9")) else ("SZ" if c6.startswith(("0", "3")) else "BJ")
            return {
                "query_key": c6,
                "code6": c6,
                "symbol": f"{prefix}{c6}",
                "stock_name": cname,
                "is_stock": True,
                "keyword": cname,
            }

    # Try live Eastmoney suggest API to see if input is an A-share name/pinyin
    try:
        r = await client.get(
            "https://searchapi.eastmoney.com/api/suggest/get",
            params={
                "input": q,
                "type": 14,
                "token": "D43BF722C8E33BDC906FB84D85E326E8",
                "count": 5,
            },
        )
        data = r.json().get("QuotationCodeTable", {}).get("Data") or []
        for row in data:
            mkt = str(row.get("MktNum") or "")
            code6 = str(row.get("Code") or "")
            name = str(row.get("Name") or "")
            classify = str(row.get("Classify") or "")
            # Exact or strong match on A-share stock
            if (
                classify == "AStock"
                and len(code6) == 6
                and code6.isdigit()
                and (q == name or q.upper() == str(row.get("PinYin") or "").upper())
            ):
                prefix = "SH" if mkt == "1" else ("SZ" if mkt == "0" else "BJ")
                return {
                    "query_key": code6,
                    "code6": code6,
                    "symbol": f"{prefix}{code6}",
                    "stock_name": name,
                    "is_stock": True,
                    "keyword": name,
                }
    except Exception:
        pass

    # Otherwise treat as a keyword / topic query (e.g. "人工智能", "固态电池", "降息")
    return {
        "query_key": q,
        "code6": "",
        "symbol": "",
        "stock_name": "",
        "is_stock": False,
        "keyword": q,
    }


def _strip_html(text: str) -> Tuple[str, bool]:
    if not text:
        return "", False
    has_html = bool(re.search(r"<[^>]+>|&[a-zA-Z#0-9]+;", text))
    unescaped = html.unescape(text)
    if "<" in unescaped and ">" in unescaped:
        # Remove inline highlight tags without inserting spaces inside Chinese phrases
        unescaped = re.sub(r"</?(?:em|strong|b|i|span|font|u)\b[^>]*>", "", unescaped, flags=re.I)
        cleaned = BeautifulSoup(unescaped, "html.parser").get_text(" ", strip=True)
    else:
        cleaned = unescaped
    return cleaned, has_html


def _parse_datetime_with_precision(raw: str) -> Tuple[str, str]:
    """Normalize source timestamps while preserving exact HH:MM precision (incl. U+00A0 / &nbsp;).

    Returns (normalized_str, precision) where precision in {'exact', 'date_only', 'unknown'}.
    Never fabricates 00:00:00 or datetime.now() for date-only or missing timestamps.
    """
    if not raw:
        return "", "unknown"
    s = html.unescape(str(raw))
    s = re.sub(r"[\u00a0\u2000-\u200f\u3000\s]+", " ", s).strip()
    if not s:
        return "", "unknown"

    # Match "YYYY-MM-DD HH:MM[:SS]" or "YYYY-MM-DDTHH:MM[:SS]" or date-only "YYYY-MM-DD"
    m = re.search(
        r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[ T]+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?(?:\.(\d+))?)?",
        s,
    )
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None and m.group(5) is not None:
            hh = int(m.group(4))
            mm = int(m.group(5))
            ss = int(m.group(6) or 0)
            # Some Eastmoney report/announcement APIs emit literal "00:00:00.000" for date-only rows
            if hh == 0 and mm == 0 and ss == 0 and m.group(7) is not None:
                return f"{y:04d}-{mo:02d}-{d:02d}", "date_only"
            return f"{y:04d}-{mo:02d}-{d:02d} {hh:02d}:{mm:02d}:{ss:02d}", "exact"
        return f"{y:04d}-{mo:02d}-{d:02d}", "date_only"

    # Handle "MM-DD HH:MM"
    m2 = re.search(r"(\d{1,2})[-/](\d{1,2})\s+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?", s)
    if m2:
        y = datetime.now().year
        ss = int(m2.group(5) or 0)
        return f"{y:04d}-{int(m2.group(1)):02d}-{int(m2.group(2)):02d} {int(m2.group(3)):02d}:{int(m2.group(4)):02d}:{ss:02d}", "exact"

    return "", "unknown"


def _normalize_datetime(raw: str) -> str:
    return _parse_datetime_with_precision(raw)[0]


def clean_text_fields(raw_title: str, raw_body: str) -> Tuple[str, str, List[str]]:
    """Run deterministic text cleaning pipeline and record applied cleaning operations."""
    tags: List[str] = []

    title_s, had_html_t = _strip_html(raw_title or "")
    body_s, had_html_b = _strip_html(raw_body or "")
    if had_html_t or had_html_b:
        tags.append("HTML标签/实体剥离")

    # Remove zero-width / BOM / control characters
    ctrl_re = re.compile(r"[\u200b-\u200f\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")
    if ctrl_re.search(title_s) or ctrl_re.search(body_s):
        title_s = ctrl_re.sub("", title_s)
        body_s = ctrl_re.sub("", body_s)
        tags.append("控制字符清理")

    # Apply boilerplate noise regexes
    for pat, label in NOISE_PATTERNS:
        new_t = pat.sub("", title_s)
        new_b = pat.sub("", body_s)
        if new_t != title_s or new_b != body_s:
            title_s, body_s = new_t, new_b
            if label not in tags:
                tags.append(label)

    # Collapse full-width spaces and redundant whitespace
    ws_re = re.compile(r"[\u3000\s]+")
    norm_t = ws_re.sub(" ", title_s).strip()
    norm_b = ws_re.sub(" ", body_s).strip()
    if norm_t != title_s or norm_b != body_s:
        tags.append("空白归一化")
    title_s, body_s = norm_t, norm_b

    # Remove redundant title prefix from body if body just starts with the exact title
    if body_s and title_s and body_s.startswith(title_s) and len(body_s) > len(title_s) + 12:
        body_s = body_s[len(title_s):].lstrip("：:，,。. -—")
        tags.append("标题正文冗余裁剪")

    if not body_s:
        body_s = title_s

    if len(body_s) > 420:
        body_s = body_s[:417].rstrip() + "..."
        tags.append("摘要截断规整")

    if not tags:
        tags.append("结构化标准规整")

    return title_s, body_s, tags


def _canonical_url(url: str) -> str:
    if not url:
        return ""
    try:
        u = urlparse(url.strip())
        return urlunparse((u.scheme.lower(), u.netloc.lower(), u.path.rstrip("/"), "", "", ""))
    except Exception:
        return url.strip()


def _title_fingerprint(title: str) -> str:
    # Strip punctuation, whitespace, and leading "股票名:" prefix
    s = re.sub(r"^[\u4e00-\u9fa5A-Za-z0-9\*]{2,8}[：:]", "", title)
    s = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", s).lower()
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def _char_ngrams(text: str, n: int = 3) -> set:
    s = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", text).lower()
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def deduplicate_items(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """3-stage deduplication: URL hash -> title fingerprint -> 3-gram Jaccard near-dup."""
    kept: List[Dict[str, Any]] = []
    kept_ngrams: List[set] = []
    seen_urls: Dict[str, int] = {}
    seen_fps: Dict[str, int] = {}
    dropped = 0

    for item in items:
        title = item.get("title", "").strip()
        if len(title) < 4:
            dropped += 1
            continue

        curl = _canonical_url(item.get("url", ""))
        fp = _title_fingerprint(title)
        grams = _char_ngrams(title)

        dup_idx: Optional[int] = None
        if curl and curl in seen_urls:
            dup_idx = seen_urls[curl]
        elif fp in seen_fps:
            dup_idx = seen_fps[fp]
        else:
            sim_threshold = 0.88 if item.get("source_type") == "announcement" else 0.78
            for idx, existing_grams in enumerate(kept_ngrams):
                if _jaccard(grams, existing_grams) >= sim_threshold:
                    dup_idx = idx
                    break

        if dup_idx is not None:
            dropped += 1
            existing = kept[dup_idx]
            # Merge cross-source resonance & engagement metrics
            existing["clicks"] = max(existing.get("clicks", 0), item.get("clicks", 0))
            existing["comments"] = max(existing.get("comments", 0), item.get("comments", 0))
            extra = existing.setdefault("extra", {})
            hits = int(extra.get("cross_source_hits", 1)) + 1
            extra["cross_source_hits"] = hits
            # Keep longer cleaned text if new item is richer
            if len(item.get("clean_text", "")) > len(existing.get("clean_text", "")) + 20:
                existing["clean_text"] = item["clean_text"]
                existing["raw_text"] = item["raw_text"]
            continue

        idx = len(kept)
        if curl:
            seen_urls[curl] = idx
        seen_fps[fp] = idx
        item.setdefault("extra", {})["cross_source_hits"] = 1
        item["dedup_key"] = hashlib.md5(
            f"{item.get('source_type','')}:{fp}:{item.get('symbol','') or item.get('query_key','')}".encode("utf-8")
        ).hexdigest()
        kept.append(item)
        kept_ngrams.append(grams)

    return kept, dropped


def score_items(items: List[Dict[str, Any]], target: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compute relevance_score (0-100) and heat_score (0-100) for ranking."""
    now = datetime.now()
    kw = (target.get("keyword") or "").strip().lower()
    code6 = (target.get("code6") or "").strip().lower()
    stock_name = (target.get("stock_name") or "").strip().lower()

    source_authority = {
        "announcement": 28.0,
        "report": 25.0,
        "news": 20.0,
        "hot": 16.0,
        "guba": 10.0,
    }

    for item in items:
        title_l = item.get("title", "").lower()
        body_l = item.get("clean_text", "").lower()
        stype = item.get("source_type", "news")

        # Parse age in hours
        age_hours = 72.0
        try:
            pub_dt = datetime.strptime(item.get("published_at", "")[:19], "%Y-%m-%d %H:%M:%S")
            age_hours = max(0.1, (now - pub_dt).total_seconds() / 3600.0)
        except Exception:
            pass

        # 1. Relevance score (well-calibrated so announcements/reports/news lead relevance)
        rel = 26.0 + source_authority.get(stype, 12.0)
        if stock_name and stock_name in title_l:
            rel += 22.0
        elif kw and kw in title_l:
            rel += 22.0
        if code6 and (code6 in title_l or code6 in body_l or item.get("symbol", "").endswith(code6)):
            rel += 10.0
        if kw and kw in body_l:
            rel += 6.0
        # Recency boost
        if age_hours <= 24:
            rel += 9.0
        elif age_hours <= 72:
            rel += 6.0
        elif age_hours <= 168:
            rel += 3.0
        item["relevance_score"] = round(min(99.0, max(15.0, rel)), 1)

        # 2. Heat score (engagement + cross-source resonance + freshness)
        clicks = int(item.get("clicks", 0))
        comments = int(item.get("comments", 0))
        hits = int(item.get("extra", {}).get("cross_source_hits", 1))
        engagement = math.log1p(clicks) * 5.4 + math.log1p(comments) * 7.8
        recency = max(0.0, 26.0 * math.exp(-age_hours / 48.0))
        resonance = min(20.0, (hits - 1) * 10.0)
        base_heat = {"hot": 28.0, "announcement": 22.0, "report": 20.0, "news": 18.0, "guba": 12.0}.get(stype, 16.0)
        heat = base_heat + engagement + recency + resonance
        item["heat_score"] = round(min(99.5, max(12.0, heat)), 1)

    return items


# ==================== LIVE SOURCE FETCHERS ====================

async def fetch_eastmoney_announcements(
    client: httpx.AsyncClient, code6: str, symbol: str, stock_name: str, query_key: str, limit: int = 12
) -> List[Dict[str, Any]]:
    if not code6:
        return []
    r = await client.get(
        "https://np-anotice-stock.eastmoney.com/api/security/ann",
        params={
            "sr": -1,
            "page_size": limit,
            "page_index": 1,
            "ann_type": "A",
            "client_source": "web",
            "stock_list": code6,
            "f_node": 0,
            "s_node": 0,
        },
    )
    data = r.json().get("data", {}).get("list") or []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []
    for row in data:
        art_code = row.get("art_code") or ""
        raw_title = row.get("title") or row.get("title_ch") or ""
        cols = [c.get("column_name", "") for c in (row.get("columns") or []) if c.get("column_name")]
        col_str = " / ".join(cols[:3]) if cols else "上市公司公告"
        pub_raw = row.get("display_time") or row.get("notice_date") or ""
        raw_body = f"【{col_str}】{raw_title}（公告编号：{art_code}，披露日期：{pub_raw[:10]}）"
        title, clean_body, tags = clean_text_fields(raw_title, raw_body)
        url = f"https://data.eastmoney.com/notices/detail/{code6}/{art_code}.html" if art_code else ""
        pub_norm, pub_prec = _parse_datetime_with_precision(pub_raw)
        results.append(
            {
                "query_key": query_key,
                "symbol": symbol,
                "stock_name": stock_name,
                "source_type": "announcement",
                "source_platform": "交易所公告·东财",
                "author": stock_name or code6,
                "title": title,
                "raw_text": raw_body,
                "clean_text": clean_body,
                "clean_tags": tags,
                "url": url,
                "published_at": pub_norm,
                "fetched_at": now_str,
                "clicks": 0,
                "comments": 0,
                "rating": cols[0] if cols else "公告",
                "extra": {
                    "art_code": art_code,
                    "columns": cols,
                    "raw_published_at": str(pub_raw),
                    "time_precision": pub_prec,
                    "timezone": "Asia/Shanghai",
                },
            }
        )
    return results


async def fetch_eastmoney_reports(
    client: httpx.AsyncClient, code6: str, symbol: str, stock_name: str, query_key: str, limit: int = 10
) -> List[Dict[str, Any]]:
    if not code6:
        return []
    r = await client.get(
        "https://reportapi.eastmoney.com/report/list",
        params={
            "industryCode": "*",
            "pageSize": limit,
            "industry": "*",
            "rating": "",
            "ratingChange": "",
            "beginTime": "2024-01-01",
            "endTime": "2028-01-01",
            "pageNo": 1,
            "fields": "",
            "qType": 0,
            "orgCode": "",
            "code": code6,
            "rcode": "",
        },
        headers={**HEADERS, "Referer": "https://data.eastmoney.com/report/stock.jshtml"},
    )
    rows = r.json().get("data") or []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []
    for row in rows:
        raw_title = row.get("title") or ""
        org = row.get("orgSName") or row.get("orgName") or "券商研究所"
        rating = row.get("emRatingName") or row.get("sRatingName") or ""
        researcher = row.get("researcher") or ""
        indu = row.get("indvInduName") or ""
        eps_this = str(row.get("predictThisYearEps") or "")
        pe_this = str(row.get("predictThisYearPe") or "")
        eps_next = str(row.get("predictNextYearEps") or "")
        info_code = row.get("infoCode") or ""
        pub_raw = row.get("publishDate") or ""

        parts = [f"机构：{org}"]
        if rating:
            parts.append(f"评级：{rating}")
        if researcher:
            parts.append(f"分析师：{researcher}")
        if indu:
            parts.append(f"行业：{indu}")
        if eps_this:
            try:
                parts.append(f"当年预测EPS：{float(eps_this):.2f}")
            except Exception:
                pass
        if pe_this:
            try:
                parts.append(f"预测PE：{float(pe_this):.2f}")
            except Exception:
                pass
        if eps_next:
            try:
                parts.append(f"次年预测EPS：{float(eps_next):.2f}")
            except Exception:
                pass

        raw_body = f"{raw_title}。" + "；".join(parts) + "。"
        title, clean_body, tags = clean_text_fields(raw_title, raw_body)
        url = f"https://data.eastmoney.com/report/info/{info_code}.html" if info_code else ""
        pub_norm, pub_prec = _parse_datetime_with_precision(pub_raw)
        results.append(
            {
                "query_key": query_key,
                "symbol": symbol,
                "stock_name": stock_name or row.get("stockName") or "",
                "source_type": "report",
                "source_platform": f"机构研报·{org}",
                "author": researcher or org,
                "title": title,
                "raw_text": raw_body,
                "clean_text": clean_body,
                "clean_tags": tags,
                "url": url,
                "published_at": pub_norm,
                "fetched_at": now_str,
                "clicks": int(row.get("count") or 0) * 120,
                "comments": 0,
                "rating": rating,
                "extra": {
                    "org": org,
                    "researcher": researcher,
                    "industry": indu,
                    "info_code": info_code,
                    "predict_eps": eps_this[:6],
                    "predict_pe": pe_this[:6],
                    "raw_published_at": str(pub_raw),
                    "time_precision": pub_prec,
                    "timezone": "Asia/Shanghai",
                },
            }
        )
    return results


async def fetch_eastmoney_news(
    client: httpx.AsyncClient, keyword: str, code6: str, symbol: str, stock_name: str, query_key: str, limit: int = 15
) -> List[Dict[str, Any]]:
    search_kw = keyword or stock_name or code6
    if not search_kw:
        return []
    param = {
        "uid": "",
        "keyword": search_kw,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "default",
                "sort": "default",
                "pageIndex": 1,
                "pageSize": limit,
                "preTag": "<em>",
                "postTag": "</em>",
            }
        },
    }
    r = await client.get(
        "https://search-api-web.eastmoney.com/search/jsonp",
        params={"cb": "cb_em", "param": json.dumps(param, ensure_ascii=False)},
        headers={**HEADERS, "Referer": "https://so.eastmoney.com/"},
    )
    txt = r.text.strip()
    start, end = txt.find("("), txt.rfind(")")
    if start < 0 or end <= start:
        return []
    payload = json.loads(txt[start + 1 : end])
    rows = payload.get("result", {}).get("cmsArticleWebOld") or []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []
    for row in rows:
        raw_title = row.get("title") or ""
        raw_body = row.get("content") or raw_title
        title, clean_body, tags = clean_text_fields(raw_title, raw_body)
        media = row.get("mediaName") or "东方财富网"
        pub_raw = row.get("date") or ""
        pub_norm, pub_prec = _parse_datetime_with_precision(pub_raw)
        results.append(
            {
                "query_key": query_key,
                "symbol": symbol,
                "stock_name": stock_name,
                "source_type": "news",
                "source_platform": f"财经新闻·{media}",
                "author": media,
                "title": title,
                "raw_text": raw_body,
                "clean_text": clean_body,
                "clean_tags": tags,
                "url": row.get("url") or "",
                "published_at": pub_norm,
                "fetched_at": now_str,
                "clicks": 0,
                "comments": 0,
                "rating": "",
                "extra": {
                    "media": media,
                    "article_code": row.get("code") or "",
                    "raw_published_at": str(pub_raw),
                    "time_precision": pub_prec,
                    "timezone": "Asia/Shanghai",
                },
            }
        )
    return results


async def fetch_sina_stock_news(
    client: httpx.AsyncClient, code6: str, symbol: str, stock_name: str, query_key: str, limit: int = 10
) -> List[Dict[str, Any]]:
    if not code6 or not symbol.startswith(("SH", "SZ")):
        return []
    sina_sym = symbol.lower()
    r = await client.get(
        f"https://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllNewsStock/symbol/{sina_sym}.phtml",
        headers={**HEADERS, "Referer": "https://finance.sina.com.cn/"},
    )
    html_text = r.content.decode("gb18030", errors="ignore")
    soup = BeautifulSoup(html_text, "html.parser")
    box = soup.find("div", class_="datelist")
    if not box:
        return []

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []
    ul = box.find("ul")
    if not ul:
        return []

    # In Sina datelist, dates and HH:MM are often separated by U+00A0 (&nbsp;) before <a> tags
    raw_html_str = html.unescape(str(ul))
    entries = re.findall(
        r"(\d{4}-\d{2}-\d{2}[\s\u00a0]+\d{2}:\d{2}(?::\d{2})?).*?<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
        raw_html_str,
        re.S,
    )
    for dt_str, href, raw_title in entries[:limit]:
        title, clean_body, tags = clean_text_fields(raw_title, raw_title)
        if not title:
            continue
        pub_norm, pub_prec = _parse_datetime_with_precision(dt_str)
        results.append(
            {
                "query_key": query_key,
                "symbol": symbol,
                "stock_name": stock_name,
                "source_type": "news",
                "source_platform": "新浪财经·个股资讯",
                "author": "新浪财经",
                "title": title,
                "raw_text": raw_title.strip(),
                "clean_text": clean_body,
                "clean_tags": tags,
                "url": href,
                "published_at": pub_norm,
                "fetched_at": now_str,
                "clicks": 0,
                "comments": 0,
                "rating": "",
                "extra": {
                    "media": "新浪财经",
                    "raw_published_at": dt_str.replace("\xa0", " ").strip(),
                    "time_precision": pub_prec,
                    "timezone": "Asia/Shanghai",
                },
            }
        )
    return results


async def fetch_eastmoney_guba(
    client: httpx.AsyncClient, code6: str, symbol: str, stock_name: str, query_key: str, limit: int = 15
) -> List[Dict[str, Any]]:
    if not code6:
        return []
    r = await client.get(
        f"https://guba.eastmoney.com/list,{code6}.html",
        headers={**HEADERS, "Referer": "https://guba.eastmoney.com/"},
    )
    m = re.search(r"var\s+article_list\s*=\s*(\{.*?\});\s*</script>", r.text, re.S)
    if not m:
        m = re.search(r"var\s+article_list\s*=\s*(\{.*?\});", r.text)
    if not m:
        return []
    payload = json.loads(m.group(1))
    rows = payload.get("re") or []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []
    for row in rows:
        # 严格只保留当前个股所属股吧内的帖子，过滤跨吧推广/财富号推荐帖
        bar_code = str(row.get("stockbar_code") or "").strip()
        if bar_code != code6:
            continue
        raw_title = str(row.get("post_title") or "").strip()
        if not raw_title:
            continue
        post_id = row.get("post_id")
        clicks = int(row.get("post_click_count") or 0)
        comments = int(row.get("post_comment_count") or 0)
        forwards = int(row.get("post_forward_count") or 0)
        author = str(row.get("user_nickname") or "股吧用户")
        pub_raw = str(row.get("post_publish_time") or row.get("post_last_time") or "")
        bar_name = str(row.get("stockbar_name") or f"{stock_name}吧")

        raw_body = f"【{bar_name}】{raw_title}（作者：{author}，阅读 {clicks} · 评论 {comments}）"
        title, clean_body, tags = clean_text_fields(raw_title, raw_body)
        url = f"https://guba.eastmoney.com/news,{code6},{post_id}.html" if post_id else f"https://guba.eastmoney.com/list,{code6}.html"
        pub_norm, pub_prec = _parse_datetime_with_precision(pub_raw)
        results.append(
            {
                "query_key": query_key,
                "symbol": symbol,
                "stock_name": stock_name,
                "source_type": "guba",
                "source_platform": f"东方财富股吧·{bar_name}",
                "author": author,
                "title": title,
                "raw_text": raw_body,
                "clean_text": clean_body,
                "clean_tags": tags,
                "url": url,
                "published_at": pub_norm,
                "fetched_at": now_str,
                "clicks": clicks,
                "comments": comments,
                "rating": "",
                "extra": {
                    "post_id": post_id,
                    "forwards": forwards,
                    "bar_name": bar_name,
                    "raw_published_at": str(pub_raw),
                    "time_precision": pub_prec,
                    "timezone": "Asia/Shanghai",
                },
            }
        )
        if len(results) >= limit:
            break
    return results


async def fetch_realtime_hotspots(keyword: str = "", limit: int = 24) -> Dict[str, Any]:
    """Fetch real-time A-share 7x24 flash news and rolling financial hotspots."""
    kw = keyword.strip()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    raw_items: List[Dict[str, Any]] = []
    sources_ok: List[str] = []

    async with httpx.AsyncClient(timeout=10.0, headers=HEADERS, follow_redirects=True) as client:
        async def _em_724():
            r = await client.get(
                "https://np-listapi.eastmoney.com/comm/web/getFastNewsList",
                params={
                    "client": "web",
                    "biz": "web_724",
                    "fastColumn": "102",
                    "sortEnd": "",
                    "pageSize": 30,
                    "req_trace": str(int(time.time() * 1000)),
                },
            )
            lst = r.json().get("data", {}).get("fastNewsList") or []
            out = []
            for row in lst:
                raw_t = row.get("title") or ""
                raw_s = row.get("summary") or raw_t
                if not raw_t and raw_s:
                    m = re.match(r"【([^】]{4,60})】", raw_s)
                    raw_t = m.group(1) if m else raw_s[:42]
                title, clean_body, tags = clean_text_fields(raw_t, raw_s)
                code = row.get("code") or ""
                out.append(
                    {
                        "query_key": kw or "MARKET_HOT",
                        "symbol": "",
                        "stock_name": "",
                        "source_type": "hot",
                        "source_platform": "东方财富·7×24快讯",
                        "author": "东方财富快讯",
                        "title": title,
                        "raw_text": raw_s,
                        "clean_text": clean_body,
                        "clean_tags": tags,
                        "url": f"https://finance.eastmoney.com/a/{code}.html" if code else "https://kuaixun.eastmoney.com/",
                        "published_at": _normalize_datetime(row.get("showTime") or ""),
                        "fetched_at": now_str,
                        "clicks": int(row.get("pinglun_Num") or 0) * 180 + 600,
                        "comments": int(row.get("pinglun_Num") or 0),
                        "rating": "重要" if str(row.get("titleColor") or "0") == "3" else "",
                        "extra": {"fast_code": code},
                    }
                )
            return out

        async def _sina_roll():
            r = await client.get(
                "https://feed.mix.sina.com.cn/api/roll/get",
                params={"pageid": "153", "lid": "2516", "k": kw, "num": "20", "page": "1"},
                headers={**HEADERS, "Referer": "https://finance.sina.com.cn/"},
            )
            lst = r.json().get("result", {}).get("data") or []
            out = []
            for row in lst:
                raw_t = row.get("title") or ""
                raw_s = row.get("intro") or raw_t
                title, clean_body, tags = clean_text_fields(raw_t, raw_s)
                ctime = row.get("ctime")
                pub = datetime.fromtimestamp(int(ctime)).strftime("%Y-%m-%d %H:%M:%S") if ctime else now_str
                out.append(
                    {
                        "query_key": kw or "MARKET_HOT",
                        "symbol": "",
                        "stock_name": "",
                        "source_type": "hot",
                        "source_platform": f"新浪财经·{row.get('media_name') or '实时热点'}",
                        "author": row.get("media_name") or "新浪财经",
                        "title": title,
                        "raw_text": raw_s,
                        "clean_text": clean_body,
                        "clean_tags": tags,
                        "url": row.get("url") or row.get("wapurl") or "",
                        "published_at": pub,
                        "fetched_at": now_str,
                        "clicks": 450,
                        "comments": 0,
                        "rating": "",
                        "extra": {"media": row.get("media_name") or "新浪财经"},
                    }
                )
            return out

        tasks = [_em_724(), _sina_roll()]
        if kw:
            tasks.append(fetch_eastmoney_news(client, kw, "", "", "", kw, limit=12))

        res_list = await asyncio.gather(*tasks, return_exceptions=True)
        names = ["东方财富7×24快讯", "新浪财经滚动热点", "东方财富热点搜索"]
        for name, res in zip(names, res_list):
            if isinstance(res, list) and res:
                sources_ok.append(name)
                raw_items.extend(res)

    if kw:
        kw_l = kw.lower()
        filtered = [i for i in raw_items if kw_l in i["title"].lower() or kw_l in i["clean_text"].lower()]
        if filtered:
            raw_items = filtered

    deduped, dropped = deduplicate_items(raw_items)
    scored = score_items(deduped, {"keyword": kw, "code6": "", "stock_name": ""})
    scored.sort(key=lambda x: (x["published_at"], x["heat_score"]), reverse=True)

    # Extract active hot topic keywords appearing in live headlines
    corpus = " ".join(i["title"] + " " + i["clean_text"] for i in scored)
    hot_tags = []
    for seed in HOT_TOPIC_SEEDS:
        cnt = corpus.count(seed)
        if cnt > 0:
            hot_tags.append({"keyword": seed, "count": cnt})
    hot_tags.sort(key=lambda x: x["count"], reverse=True)
    if len(hot_tags) < 8:
        existing = {h["keyword"] for h in hot_tags}
        for seed in HOT_TOPIC_SEEDS:
            if seed not in existing:
                hot_tags.append({"keyword": seed, "count": 1})
            if len(hot_tags) >= 10:
                break

    return {
        "keyword": kw,
        "sources_used": sources_ok,
        "raw_count": len(raw_items),
        "clean_count": len(scored),
        "dedup_dropped": dropped,
        "hot_keywords": hot_tags[:10],
        "items": scored[:limit],
        "updated_at": now_str,
    }


async def crawl_offmarket_intel(query: str, sources: Optional[List[str]] = None) -> Dict[str, Any]:
    """Full concurrent multi-source A-share off-market crawl -> clean -> deduplicate -> score."""
    t0 = time.perf_counter()
    allowed = set(sources or ["news", "announcement", "report", "guba"])

    async with httpx.AsyncClient(timeout=10.0, headers=HEADERS, follow_redirects=True) as client:
        target = await resolve_ashare_target(client, query)
        code6 = target["code6"]
        symbol = target["symbol"]
        stock_name = target["stock_name"]
        query_key = target["query_key"]
        keyword = target["keyword"]

        coros: List[Tuple[str, Any]] = []
        if "news" in allowed:
            coros.append(("东方财富新闻搜索", fetch_eastmoney_news(client, keyword, code6, symbol, stock_name, query_key)))
            if code6:
                coros.append(("新浪财经个股新闻", fetch_sina_stock_news(client, code6, symbol, stock_name, query_key)))
        if "announcement" in allowed and code6:
            coros.append(("交易所上市公司公告", fetch_eastmoney_announcements(client, code6, symbol, stock_name, query_key)))
        if "report" in allowed and code6:
            coros.append(("东方财富机构研报", fetch_eastmoney_reports(client, code6, symbol, stock_name, query_key)))
        if "guba" in allowed and code6:
            coros.append(("东方财富股吧热帖", fetch_eastmoney_guba(client, code6, symbol, stock_name, query_key)))

        raw_items: List[Dict[str, Any]] = []
        source_status: List[Dict[str, Any]] = []
        sources_used: List[str] = []

        if coros:
            outputs = await asyncio.gather(*(c[1] for c in coros), return_exceptions=True)
            for (src_name, _), out in zip(coros, outputs):
                if isinstance(out, Exception):
                    source_status.append({"source": src_name, "ok": False, "count": 0, "error": str(out)[:120]})
                else:
                    sources_used.append(src_name)
                    source_status.append({"source": src_name, "ok": True, "count": len(out)})
                    raw_items.extend(out)

    deduped, dropped = deduplicate_items(raw_items)
    scored = score_items(deduped, target)
    duration_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "target": target,
        "sources_used": sources_used,
        "source_status": source_status,
        "raw_count": len(raw_items),
        "clean_count": len(scored),
        "dedup_dropped": dropped,
        "duration_ms": duration_ms,
        "items": scored,
    }
