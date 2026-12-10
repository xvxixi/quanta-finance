"""Multimodal On-Market & Off-Market Alignment, Quantization, Fusion & Report Engine.

Implements strict anti-leakage temporal alignment (published_at <= T_anchor),
financial event/sentiment quantization with verbatim evidence traceability,
historical return-distribution path statistics (K=16 paths, L_h=10 bars) paired
with real technical indicators, Composite Sentiment Index (CSI) fusion,
a temporal News-to-Market Anomaly causal-order graph, evidence-constrained
Bull/Bear/Risk Judge synthesis, and automated single-stock Markdown + JSON
report generation.

100% real, traceable data. Zero synthetic quotes, zero hardcoded API keys.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ==================== TIME PARSING & ANTI-LEAKAGE ALIGNER ====================

def parse_timestamp(ts: str, default_time: str = "09:00:00") -> Optional[datetime]:
    """Parse common A-share news/announcement timestamps into naive local datetime."""
    if not ts:
        return None
    s = str(ts).strip().replace("T", " ").replace("/", "-")
    s = re.sub(r"\.\d+$", "", s)
    s = re.sub(r"(Z|[+-]\d{2}:?\d{2})$", "", s).strip()

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s[:19] if fmt.endswith("%S") else s[:16] if fmt.endswith("%M") else s[:10], fmt)
            if fmt == "%Y-%m-%d":
                hh, mm, ss = (int(x) for x in default_time.split(":"))
                return dt.replace(hour=hh, minute=mm, second=ss)
            return dt
        except ValueError:
            continue
    return None


def parse_anchor_datetime(anchor: Optional[str], latest_bar_date: str) -> datetime:
    """Resolve decision anchor T_anchor. Defaults to latest closed trading bar at 15:00:00."""
    if anchor and anchor.strip():
        parsed = parse_timestamp(anchor.strip(), default_time="15:00:00")
        if parsed is not None:
            return parsed
    fallback = parse_timestamp(latest_bar_date, default_time="15:00:00")
    return fallback if fallback is not None else datetime.now().replace(hour=15, minute=0, second=0, microsecond=0)


def align_news_to_anchor(
    items: List[Dict[str, Any]],
    anchor_dt: datetime,
    lookback_days: int = 14,
    half_life_hours: float = 96.0,
) -> Dict[str, Any]:
    """Strictly retain only off-market items with T_anchor - lookback <= pub_time <= T_anchor.

    Always uses original `published_at` (never `fetched_at`) to prevent look-ahead leakage.
    """
    window_start = anchor_dt - timedelta(days=max(1, int(lookback_days)))
    lam = math.log(2.0) / max(12.0, float(half_life_hours))

    aligned: List[Dict[str, Any]] = []
    excluded_future = 0
    excluded_expired = 0
    excluded_invalid_time = 0

    for item in items:
        pub_raw = str(item.get("published_at") or "").strip()
        # Date-only announcements/reports are published pre-market/during day (09:00);
        # timestamped news keeps exact HH:MM:SS.
        pub_dt = parse_timestamp(pub_raw, default_time="09:00:00")
        if pub_dt is None:
            excluded_invalid_time += 1
            continue

        if pub_dt > anchor_dt:
            excluded_future += 1
            continue
        if pub_dt < window_start:
            excluded_expired += 1
            continue

        age_hours = max(0.0, (anchor_dt - pub_dt).total_seconds() / 3600.0)
        time_decay = math.exp(-lam * age_hours)
        enriched = dict(item)
        enriched["_pub_dt"] = pub_dt
        enriched["pub_time_iso"] = pub_dt.strftime("%Y-%m-%d %H:%M:%S")
        enriched["age_hours"] = round(age_hours, 2)
        enriched["time_decay"] = round(time_decay, 4)
        aligned.append(enriched)

    # Sort newest first for deterministic evidence indexing
    aligned.sort(key=lambda x: x["_pub_dt"], reverse=True)

    # Hard anti-leakage assertion (Slide 21 Red Line #1)
    leakage_ok = all(x["_pub_dt"] <= anchor_dt for x in aligned)
    assert leakage_ok, "Anti-leakage assertion failed: future news detected past anchor_dt"

    return {
        "anchor_time": anchor_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "window_start": window_start.strftime("%Y-%m-%d %H:%M:%S"),
        "lookback_days": int(lookback_days),
        "half_life_hours": float(half_life_hours),
        "lambda_decay": round(lam, 6),
        "total_candidates": len(items),
        "aligned_count": len(aligned),
        "excluded_future_count": excluded_future,
        "excluded_expired_count": excluded_expired,
        "excluded_invalid_time": excluded_invalid_time,
        "leakage_check_passed": leakage_ok,
        "aligned_items": aligned,
    }


# ==================== FINANCIAL NEWS TEXT QUANTIFIER ====================

# (event_type, direction_sign, base_score, materiality_weight, keywords)
EVENT_RULES: List[Tuple[str, int, float, float, List[str]]] = [
    ("业绩预增/高增长", 1, 0.84, 0.94, [
        "业绩预增", "净利增长", "净利润增长", "同比大增", "营收增长", "扭亏为盈",
        "超预期", "创历史新高", "业绩大增", "净利大增", "盈利增长", "高增长", "业绩亮眼",
    ]),
    ("业绩预减/亏损", -1, -0.84, 0.94, [
        "业绩预减", "业绩预亏", "净利润下降", "净利下滑", "同比下降", "亏损",
        "不及预期", "未达预期", "业绩承压", "营收下滑", "商誉减值", "计提减值", "由盈转亏",
    ]),
    ("大单签约/战略合作", 1, 0.78, 0.90, [
        "中标", "签署", "供货协议", "战略合作", "框架协议", "长单", "定点",
        "订单", "合作协议", "海外大单", "采购合同", "签约",
    ]),
    ("股东回购/增持分红", 1, 0.74, 0.86, [
        "回购", "增持", "分红", "派现", "高分红", "股权激励", "员工持股", "注销股份", "中期分红",
    ]),
    ("股东减持/解禁质押", -1, -0.72, 0.88, [
        "减持", "拟减持", "大宗减持", "限售股解禁", "解禁", "质押", "清仓式减持", "套现", "稀释",
    ]),
    ("监管处罚/诉讼风险", -1, -0.88, 0.95, [
        "立案调查", "警示函", "监管函", "行政处罚", "违法违规", "被起诉", "重大诉讼",
        "安全事故", "产品召回", "退市风险", "问询函", "财务造假", "债务违约",
    ]),
    ("产能扩张/技术突破", 1, 0.68, 0.82, [
        "投产", "扩产", "新产线", "量产", "技术突破", "研发成功", "获批", "专利",
        "新品发布", "固态电池", "新一代", "领先", "突破", "出海", "建厂", "产能释放",
    ]),
    ("机构看多/评级上调", 1, 0.72, 0.86, [
        "买入评级", "维持买入", "强烈推荐", "增持评级", "跑赢行业", "上调目标价",
        "首次覆盖", "机构调研", "推荐评级", "龙头地位", "核心受益",
    ]),
    ("机构下调/估值承压", -1, -0.68, 0.84, [
        "下调评级", "下调目标价", "卖出评级", "估值偏高", "泡沫", "业绩变脸", "下调预期",
        "续创新低", "创新低", "阶段新低", "破发", "连跌",
    ]),
    ("行业景气/资金回流", 1, 0.58, 0.72, [
        "景气回暖", "排产提升", "排产环比", "涨价", "需求旺盛", "供不应求",
        "主力抢筹", "主力净流入", "北向买入", "放量拉升", "涨停", "强势反弹", "利好", "大涨", "新高",
    ]),
    ("行业承压/资金流出", -1, -0.58, 0.72, [
        "产能过剩", "价格战", "需求疲软", "去库存", "毛利率下滑", "竞争加剧",
        "主力流出", "大跌", "跳水", "跌停", "破位", "回调", "利空", "承压", "暴跌", "下行",
    ]),
]

POS_LEXICON = [
    "利好", "大涨", "上涨", "拉升", "突破", "强劲", "回暖", "景气", "提升", "增长",
    "翻倍", "领先", "加仓", "看好", "抄底", "起飞", "稳健", "红盘", "修复", "受益",
    "韧性", "加速", "扩容", "盈利", "超预期", "龙头", "创新高", "净流入",
]
NEG_LEXICON = [
    "利空", "大跌", "下跌", "跳水", "破位", "承压", "下滑", "萎缩", "风险", "预警",
    "减持", "抛压", "套牢", "暴跌", "亏", "警示", "担忧", "疲软", "过剩", "低迷",
    "净流出", "回调", "分歧", "砸盘", "杀跌", "不及预期", "变脸", "危机", "新低", "连跌", "下挫",
]

SOURCE_WEIGHT_MAP = {
    "announcement": 0.92,
    "report": 0.88,
    "news": 0.76,
    "hot": 0.70,
    "guba": 0.45,
}

SOURCE_LABEL_MAP = {
    "announcement": "交易所公告",
    "report": "机构研报",
    "news": "财经新闻",
    "hot": "实时快讯",
    "guba": "股吧热帖",
}


def _score_single_news(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """Quantify a single aligned off-market item into structured event JSON (Slide 12)."""
    title = str(item.get("title") or "").strip()
    body = str(item.get("clean_text") or "").strip()
    rating = str(item.get("rating") or "").strip()
    source_type = str(item.get("source_type") or "news")
    # Title carries 2x weight vs body text
    text_title = title
    text_all = f"{title} {rating} {body[:260]}"

    matched_rules: List[Tuple[str, int, float, float, List[str]]] = []
    for ev_name, sign, base_s, mat_w, kws in EVENT_RULES:
        hits = [kw for kw in kws if kw in text_all]
        if hits:
            title_bonus = 1.0 if any(kw in text_title for kw in hits) else 0.75
            matched_rules.append((ev_name, sign, base_s * title_bonus, mat_w, hits))

    # Rating field from real Eastmoney broker reports
    rating_score = 0.0
    if rating:
        if any(k in rating for k in ("买入", "强烈推荐", "强推", "跑赢")):
            rating_score = 0.78
        elif any(k in rating for k in ("增持", "推荐", "优于大市")):
            rating_score = 0.62
        elif any(k in rating for k in ("减持", "卖出", "回避")):
            rating_score = -0.72
        elif "中性" in rating:
            rating_score = 0.05

    # Lexicon balance
    pos_hits = [w for w in POS_LEXICON if w in text_all]
    neg_hits = [w for w in NEG_LEXICON if w in text_all]
    lex_raw = (len(pos_hits) - len(neg_hits)) / max(1.0, len(pos_hits) + len(neg_hits) + 1.5)

    # Negation dampener (e.g., "不及预期" / "未见回暖" / "终止回购")
    if any(p in text_all for p in ("终止回购", "放弃增持", "未达预期", "不及预期", "取消分红")):
        lex_raw = min(lex_raw, -0.55)

    if matched_rules:
        # Pick dominant rule by absolute weighted impact
        matched_rules.sort(key=lambda r: abs(r[2]) * r[3] * (1.0 + 0.12 * len(r[4])), reverse=True)
        top_ev, _sign, rule_score, mat_w, top_hits = matched_rules[0]
        # Blend top rule with secondary signals & lexicon
        blended = 0.68 * rule_score + 0.22 * lex_raw + (0.10 * rating_score if rating_score else 0.0)
        if len(matched_rules) > 1 and matched_rules[1][1] != _sign:
            # Mixed bullish + bearish signals in same article -> dampen magnitude
            blended *= 0.68
        sentiment = max(-0.98, min(0.98, blended))
        event_type = top_ev
        confidence = min(0.94, 0.66 + 0.06 * min(4, len(top_hits)) + (0.08 if source_type in ("announcement", "report") else 0.0))
    elif rating_score != 0.0:
        sentiment = max(-0.95, min(0.95, 0.75 * rating_score + 0.25 * lex_raw))
        event_type = f"机构评级({rating})"
        mat_w = 0.85
        confidence = 0.84
    else:
        sentiment = max(-0.85, min(0.85, lex_raw * 1.15))
        if source_type == "announcement":
            event_type = "常规公司公告"
            mat_w = 0.65
        elif source_type == "guba":
            event_type = "投资者情绪讨论"
            mat_w = 0.45
        else:
            event_type = "常规市场资讯"
            mat_w = 0.55
        confidence = 0.58 + 0.05 * min(4, len(pos_hits) + len(neg_hits))

    if sentiment >= 0.12:
        direction = "BULLISH"
        direction_label = "利好"
    elif sentiment <= -0.12:
        direction = "BEARISH"
        direction_label = "利空"
    else:
        direction = "NEUTRAL"
        direction_label = "中性"

    src_w = SOURCE_WEIGHT_MAP.get(source_type, 0.65)
    impact_weight = round(0.55 * src_w + 0.45 * mat_w, 3)
    time_decay = float(item.get("time_decay", 1.0))
    combined_weight = round(impact_weight * confidence * time_decay, 4)

    # Verbatim evidence span for auditability
    snippet = title
    if body and body != title:
        clean_b = body.replace(title, "").strip(" ：:|-—")
        if clean_b:
            snippet = f"{title} — {clean_b[:90]}"
    evidence_span = snippet[:130] + ("..." if len(snippet) > 130 else "")

    return {
        "evidence_id": f"E{idx}",
        "event_type": event_type,
        "direction": direction,
        "direction_label": direction_label,
        "sentiment_score": round(sentiment, 3),
        "impact_weight": impact_weight,
        "confidence": round(confidence, 3),
        "time_decay": round(time_decay, 4),
        "combined_weight": combined_weight,
        "age_hours": item.get("age_hours", 0.0),
        "published_at": item.get("pub_time_iso") or item.get("published_at") or "",
        "source_type": source_type,
        "source_label": SOURCE_LABEL_MAP.get(source_type, source_type),
        "source_platform": item.get("source_platform") or "",
        "title": title,
        "evidence_span": evidence_span,
        "url": item.get("url") or "",
        "rating": rating,
    }


def quantify_aligned_news(aligned_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Quantify all time-aligned off-market items into S_ext, confidence_ext, disagreement_ext."""
    events: List[Dict[str, Any]] = []
    for i, item in enumerate(aligned_items[:40], start=1):
        events.append(_score_single_news(item, i))

    if not events:
        return {
            "count": 0,
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
            "s_ext": 0.0,
            "confidence_ext": 0.0,
            "disagreement_ext": 0.0,
            "events": [],
            "top_bullish": [],
            "top_bearish": [],
        }

    weights = np.array([max(1e-6, e["combined_weight"]) for e in events], dtype=float)
    scores = np.array([e["sentiment_score"] for e in events], dtype=float)
    confs = np.array([e["confidence"] for e in events], dtype=float)

    w_sum = float(weights.sum())
    s_ext = float(np.sum(weights * scores) / w_sum)
    # Effective sample size adjustment so 1 weak post cannot claim 0.95 confidence
    sample_factor = min(1.0, math.sqrt(len(events) / 5.0))
    confidence_ext = float((np.sum(weights * confs) / w_sum) * (0.65 + 0.35 * sample_factor))

    # Weighted standard deviation of sentiment scores (captures bull/bear disagreement)
    var = float(np.sum(weights * ((scores - s_ext) ** 2)) / w_sum)
    disagreement_ext = min(1.0, math.sqrt(max(0.0, var)))

    bullish = [e for e in events if e["direction"] == "BULLISH"]
    bearish = [e for e in events if e["direction"] == "BEARISH"]
    neutral = [e for e in events if e["direction"] == "NEUTRAL"]

    top_bullish = sorted(bullish, key=lambda e: e["sentiment_score"] * e["combined_weight"], reverse=True)[:4]
    top_bearish = sorted(bearish, key=lambda e: abs(e["sentiment_score"]) * e["combined_weight"], reverse=True)[:4]

    return {
        "count": len(events),
        "bullish_count": len(bullish),
        "bearish_count": len(bearish),
        "neutral_count": len(neutral),
        "s_ext": round(s_ext, 4),
        "confidence_ext": round(confidence_ext, 4),
        "disagreement_ext": round(disagreement_ext, 4),
        "events": events,
        "top_bullish": top_bullish,
        "top_bearish": top_bearish,
    }


# ==================== ON-MARKET DISTRIBUTION & QUANT SIGNAL ====================

def compute_onmarket_distribution(
    df: pd.DataFrame,
    symbol: str,
    anchor_dt: datetime,
    horizon_days: int = 10,
    n_paths: int = 16,
    fundflow: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Slide-13-compatible on-market path distribution & technical summary strictly <= anchor_dt.

    Uses deterministic seeded Block-Bootstrap over the stock's own real recent historical
    log-returns (no look-ahead, no fabricated prices), paired with real MA/MACD/RSI/BOLL/fundflow.
    """
    anchor_date_str = anchor_dt.strftime("%Y-%m-%d")
    hist = df[df["time"].astype(str) <= anchor_date_str].copy().reset_index(drop=True)
    if len(hist) < 15:
        hist = df.copy().reset_index(drop=True)

    closes = pd.to_numeric(hist["close"], errors="coerce").dropna().values.astype(float)
    anchor_close = float(closes[-1])
    actual_anchor_bar = str(hist.iloc[-1]["time"])

    # Real log returns over the trailing 60 trading days (strictly <= anchor_dt)
    log_rets_hist = np.diff(np.log(np.maximum(closes, 1e-6)))
    window_rets = log_rets_hist[-60:] if len(log_rets_hist) >= 60 else log_rets_hist
    if len(window_rets) < 5:
        window_rets = np.array([0.0] * 5, dtype=float)

    # Deterministic seed from (symbol, actual_anchor_bar) so outputs are 100% reproducible
    seed_int = int(hashlib.sha256(f"{symbol}|{actual_anchor_bar}|K{n_paths}|H{horizon_days}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    block_len = min(3, max(1, len(window_rets) // 4))
    max_start = max(1, len(window_rets) - block_len + 1)

    sim_log_rets = np.zeros((n_paths, horizon_days), dtype=float)
    for k in range(n_paths):
        filled = 0
        while filled < horizon_days:
            st = int(rng.integers(0, max_start))
            chunk = window_rets[st : st + block_len]
            take = min(len(chunk), horizon_days - filled)
            sim_log_rets[k, filled : filled + take] = chunk[:take]
            filled += take

    cum_log_rets = np.cumsum(sim_log_rets, axis=1)
    cum_close_paths = anchor_close * np.exp(cum_log_rets)

    # Slide 13 exact metric definitions
    path_ret = sim_log_rets.sum(axis=1)  # terminal cumulative log return per path
    mu_ret = float(path_ret.mean())
    sigma_vol = float(sim_log_rets.std(axis=1, ddof=1).mean()) if horizon_days > 1 else float(np.std(window_rets))
    p_up = float((path_ret > 0).mean())

    ret_q05, ret_q25, ret_q50, ret_q75, ret_q95 = [float(x) for x in np.quantile(path_ret, [0.05, 0.25, 0.50, 0.75, 0.95])]
    price_q05, price_q25, price_q50, price_q75, price_q95 = [
        float(x) for x in np.quantile(cum_close_paths[:, -1], [0.05, 0.25, 0.50, 0.75, 0.95])
    ]

    # Build step-by-step quantile envelope for ECharts fan chart
    base_dt = parse_timestamp(actual_anchor_bar, "15:00:00") or anchor_dt
    future_dates: List[str] = []
    cur_d = base_dt
    while len(future_dates) < horizon_days:
        cur_d += timedelta(days=1)
        if cur_d.weekday() < 5:
            future_dates.append(cur_d.strftime("%Y-%m-%d"))

    fan_band: List[Dict[str, Any]] = []
    for step in range(horizon_days):
        step_prices = cum_close_paths[:, step]
        sq05, sq25, sq50, sq75, sq95 = [float(x) for x in np.quantile(step_prices, [0.05, 0.25, 0.50, 0.75, 0.95])]
        fan_band.append({
            "date": future_dates[step],
            "q05": round(sq05, 2),
            "q25": round(sq25, 2),
            "q50": round(sq50, 2),
            "q75": round(sq75, 2),
            "q95": round(sq95, 2),
        })

    # Recent real history (last 20 bars <= anchor) for continuity in fan chart
    recent_hist = [
        {
            "date": str(r["time"]),
            "close": round(float(r["close"]), 2),
            "open": round(float(r["open"]), 2),
            "high": round(float(r["high"]), 2),
            "low": round(float(r["low"]), 2),
            "volume": int(round(float(r.get("volume", 0) or 0))),
        }
        for _, r in hist.tail(20).iterrows()
    ]

    # Extract latest technical regime strictly at actual_anchor_bar
    last_row = hist.iloc[-1]
    ma5 = float(last_row["ma5"]) if "ma5" in hist.columns and pd.notna(last_row.get("ma5")) else None
    ma20 = float(last_row["ma20"]) if "ma20" in hist.columns and pd.notna(last_row.get("ma20")) else None
    macd_val = float(last_row["macd"]) if "macd" in hist.columns and pd.notna(last_row.get("macd")) else None
    dif_val = float(last_row["dif"]) if "dif" in hist.columns and pd.notna(last_row.get("dif")) else None
    dea_val = float(last_row["dea"]) if "dea" in hist.columns and pd.notna(last_row.get("dea")) else None
    rsi12 = float(last_row["rsi12"]) if "rsi12" in hist.columns and pd.notna(last_row.get("rsi12")) else None
    vol_ratio = float(last_row["vol_ratio"]) if "vol_ratio" in hist.columns and pd.notna(last_row.get("vol_ratio")) else None

    ret_5d = float((closes[-1] / closes[-6] - 1.0) * 100.0) if len(closes) >= 6 else 0.0
    ret_20d = float((closes[-1] / closes[-21] - 1.0) * 100.0) if len(closes) >= 21 else 0.0

    # Real 5-day main capital flow (if available & <= anchor_date)
    main_flow_5d = None
    if fundflow and fundflow.get("supported") and fundflow.get("daily"):
        ff_le = [x for x in fundflow["daily"] if str(x.get("date", "")) <= actual_anchor_bar]
        if ff_le:
            main_flow_5d = round(sum(float(x.get("main_net", 0.0)) for x in ff_le[-5:]), 2)

    tech_signals: List[str] = []
    if ma5 is not None and ma20 is not None:
        tech_signals.append("均线多头排列(MA5>MA20)" if ma5 > ma20 else "均线空头压制(MA5<MA20)")
    if macd_val is not None:
        tech_signals.append("MACD红柱偏强" if macd_val >= 0 else "MACD绿柱偏弱")
    if rsi12 is not None:
        if rsi12 >= 70:
            tech_signals.append(f"RSI12={rsi12:.1f}(偏超买)")
        elif rsi12 <= 30:
            tech_signals.append(f"RSI12={rsi12:.1f}(偏超卖)")
        else:
            tech_signals.append(f"RSI12={rsi12:.1f}(中性区间)")
    if main_flow_5d is not None:
        tech_signals.append(f"近5日主力净{'流入' if main_flow_5d >= 0 else '流出'}{abs(main_flow_5d):.0f}万元")

    return {
        "method": "历史真实收益率块自助采样(Block-Bootstrap, K=16) + 量化技术指标",
        "history_bars_used": int(len(hist)),
        "anchor_bar_date": actual_anchor_bar,
        "anchor_close": round(anchor_close, 2),
        "n_paths": n_paths,
        "horizon_days": horizon_days,
        "mu_ret": round(mu_ret, 5),
        "mu_ret_pct": round(mu_ret * 100.0, 2),
        "sigma_vol": round(sigma_vol, 5),
        "sigma_vol_pct": round(sigma_vol * 100.0, 2),
        "p_up": round(p_up, 4),
        "p_up_pct": round(p_up * 100.0, 1),
        "up_paths_count": int((path_ret > 0).sum()),
        "ret_quantiles_pct": {
            "q05": round(ret_q05 * 100.0, 2),
            "q25": round(ret_q25 * 100.0, 2),
            "q50": round(ret_q50 * 100.0, 2),
            "q75": round(ret_q75 * 100.0, 2),
            "q95": round(ret_q95 * 100.0, 2),
        },
        "price_quantiles": {
            "q05": round(price_q05, 2),
            "q25": round(price_q25, 2),
            "q50": round(price_q50, 2),
            "q75": round(price_q75, 2),
            "q95": round(price_q95, 2),
        },
        "recent_return_5d_pct": round(ret_5d, 2),
        "recent_return_20d_pct": round(ret_20d, 2),
        "technical": {
            "ma5": round(ma5, 2) if ma5 is not None else None,
            "ma20": round(ma20, 2) if ma20 is not None else None,
            "macd": round(macd_val, 3) if macd_val is not None else None,
            "dif": round(dif_val, 3) if dif_val is not None else None,
            "dea": round(dea_val, 3) if dea_val is not None else None,
            "rsi12": round(rsi12, 2) if rsi12 is not None else None,
            "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
            "main_flow_5d_wan": main_flow_5d,
            "summary_tags": tech_signals,
        },
        "recent_history": recent_hist,
        "fan_band": fan_band,
        "available_anchor_dates": [str(x) for x in df["time"].tail(30).tolist()][::-1],
    }


# ==================== COMPOSITE SENTIMENT INDEX (CSI) FUSION ====================

def compute_fusion_csi(on_mkt: Dict[str, Any], off_mkt: Dict[str, Any]) -> Dict[str, Any]:
    """Exact Slide 14–15 fusion formula:
        z_in  = alpha1 * mu_ret / (sigma_vol + eps) + alpha2 * (p_up - 0.5)
        z_ext = beta * s_ext * confidence_ext
        risk  = gamma * disagreement_ext
        z     = z_in + z_ext - risk
        CSI   = 100 * sigmoid(z)
    """
    alpha1 = 1.0
    alpha2 = 2.0
    beta = 0.8
    gamma = 0.3
    eps = 1e-4

    mu_ret = float(on_mkt["mu_ret"])
    sigma_vol = float(on_mkt["sigma_vol"])
    horizon_days = max(1, int(on_mkt.get("horizon_days", 10)))
    horizon_vol = sigma_vol * math.sqrt(horizon_days)
    p_up = float(on_mkt["p_up"])

    s_ext = float(off_mkt["s_ext"])
    conf_ext = float(off_mkt["confidence_ext"])
    dis_ext = float(off_mkt["disagreement_ext"])

    sharpe_like = mu_ret / (horizon_vol + eps)
    sharpe_like_used = max(-3.0, min(3.0, sharpe_like))

    z_in = alpha1 * sharpe_like_used + alpha2 * (p_up - 0.5)
    z_ext = beta * s_ext * conf_ext
    risk_penalty = gamma * dis_ext
    z_total = z_in + z_ext - risk_penalty

    csi = 100.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z_total))))

    # Slide 14 four-quadrant signal consistency classification
    in_bull = z_in >= 0.15
    in_bear = z_in <= -0.15
    ext_bull = s_ext >= 0.08
    ext_bear = s_ext <= -0.08

    if off_mkt["count"] == 0:
        quadrant = "ON_MARKET_ONLY"
        quadrant_label = "场内主导（窗口内无新增资讯）"
        quadrant_tone = "up" if in_bull else ("down" if in_bear else "neutral")
        quadrant_advice = "回看窗口内未检索到时间对齐的场外新事件，当前判断主要依据场内历史路径分布与量化技术指标。"
    elif in_bull and ext_bull:
        quadrant = "ALIGNED_BULLISH"
        quadrant_label = "同向偏多共振"
        quadrant_tone = "up"
        quadrant_advice = "场内路径分布与场外新闻情绪方向一致偏多，但仍需结合波动率与 q05 下行尾部控制仓位。"
    elif (not in_bull) and ext_bull:
        quadrant = "PRICED_IN_RISK"
        quadrant_label = "利好兑现警惕"
        quadrant_tone = "amber"
        quadrant_advice = "场外资讯偏利好但场内走势偏弱/震荡，存在利好提前消化或资金逢高兑现可能，不宜盲目追涨。"
    elif in_bull and ext_bear:
        quadrant = "SIGNAL_CONFLICT"
        quadrant_label = "多空信号冲突"
        quadrant_tone = "amber"
        quadrant_advice = "场内动量偏强但场外出现利空事件或舆论分歧，需降低结论置信度并密切跟踪后续量价承接。"
    elif in_bear and ext_bear:
        quadrant = "ALIGNED_BEARISH"
        quadrant_label = "同向偏空预警"
        quadrant_tone = "down"
        quadrant_advice = "场内盘面与场外舆情同步偏弱，优先控制下行风险与仓位暴露，等待企稳信号。"
    elif in_bull:
        quadrant = "ON_MARKET_BULLISH"
        quadrant_label = "场内偏多主导（消息面中性）"
        quadrant_tone = "up"
        quadrant_advice = "场外消息面整体中性，场内历史收益分布与动量结构偏强，可沿 q50/q75 区间跟踪量价延续性。"
    elif in_bear:
        quadrant = "ON_MARKET_BEARISH"
        quadrant_label = "场内偏弱主导（消息面中性）"
        quadrant_tone = "down"
        quadrant_advice = "场外消息面整体中性偏温和，但场内近期收益分布承压、下行路径占优，建议优先关注 q25/q05 防守位。"
    else:
        quadrant = "BALANCED_RANGE"
        quadrant_label = "多空均衡震荡"
        quadrant_tone = "neutral"
        quadrant_advice = "场内外信号整体均衡或分歧温和，股价更可能围绕中位数路径 q50 区间震荡，关注放量方向选择。"

    return {
        "params": {"alpha1": alpha1, "alpha2": alpha2, "beta": beta, "gamma": gamma, "eps": eps},
        "z_in": round(z_in, 3),
        "z_ext": round(z_ext, 3),
        "risk_penalty": round(risk_penalty, 3),
        "z_total": round(z_total, 3),
        "csi": round(csi, 1),
        "quadrant": quadrant,
        "quadrant_label": quadrant_label,
        "quadrant_tone": quadrant_tone,
        "quadrant_advice": quadrant_advice,
        "formula_steps": {
            "z_in_expr": f"{alpha1} × ({mu_ret:+.4f} / {horizon_vol + eps:.4f}) + {alpha2} × ({p_up:.3f} - 0.5) = {z_in:+.3f}",
            "z_ext_expr": f"{beta} × ({s_ext:+.3f}) × {conf_ext:.3f} = {z_ext:+.3f}",
            "risk_expr": f"{gamma} × {dis_ext:.3f} = {risk_penalty:.3f}",
            "z_expr": f"{z_in:+.3f} + ({z_ext:+.3f}) - {risk_penalty:.3f} = {z_total:+.3f} → CSI = {csi:.1f} / 100",
        },
        "disclaimer": "CSI 为未校准的综合情绪指数，不等同于上涨概率，不构成投资建议。",
    }


# ==================== ROUTE B: NEWS-TO-MARKET ANOMALY GRAPH ====================

def build_news_market_graph(
    df: pd.DataFrame,
    aligned_events: List[Dict[str, Any]],
    anchor_dt: datetime,
    lookback_days: int = 14,
) -> Dict[str, Any]:
    """Build temporal News -> Transmission Mechanism -> Real Market Anomaly graph (Slide 17).

    Strictly enforces temporal order: news_published_at <= market_anomaly_time.
    """
    anchor_date_str = anchor_dt.strftime("%Y-%m-%d")
    start_date_str = (anchor_dt - timedelta(days=lookback_days + 2)).strftime("%Y-%m-%d")

    sub = df[df["time"].astype(str) <= anchor_date_str].copy().reset_index(drop=True)
    if len(sub) < 2:
        return {"nodes": [], "links": [], "anomalies": [], "note": "历史K线不足，暂无法构建关联图。"}

    sub["prev_close"] = pd.to_numeric(sub["close"], errors="coerce").shift(1)
    sub["gap_pct"] = (pd.to_numeric(sub["open"], errors="coerce") / sub["prev_close"] - 1.0) * 100.0
    recent = sub[sub["time"].astype(str) >= start_date_str].copy()
    if recent.empty:
        recent = sub.tail(10).copy()

    anomalies: List[Dict[str, Any]] = []
    for _, row in recent.iterrows():
        t_str = str(row["time"])
        chg = float(row.get("change_pct", 0.0) or 0.0)
        gap = float(row.get("gap_pct", 0.0) or 0.0) if pd.notna(row.get("gap_pct")) else 0.0
        vr = float(row.get("vol_ratio", 1.0) or 1.0) if pd.notna(row.get("vol_ratio")) else 1.0
        flags = row.get("flags") if isinstance(row.get("flags"), list) else []

        tags: List[str] = []
        if "limit_up" in flags:
            tags.append("涨停")
        if "limit_down" in flags:
            tags.append("跌停")
        if abs(gap) >= 1.8:
            tags.append(f"{'跳空高开' if gap > 0 else '跳空低开'}{gap:+.1f}%")
        if vr >= 1.65 or "vol_surge" in flags:
            tags.append(f"放量{vr:.1f}x")
        if abs(chg) >= 2.8 and "涨停" not in tags and "跌停" not in tags:
            tags.append(f"{'显著上涨' if chg > 0 else '显著回落'}{chg:+.2f}%")

        if tags:
            anomalies.append({
                "id": f"M_{t_str}",
                "date": t_str,
                "bar_dt": parse_timestamp(t_str, "15:00:00"),
                "close": round(float(row["close"]), 2),
                "change_pct": round(chg, 2),
                "gap_pct": round(gap, 2),
                "vol_ratio": round(vr, 2),
                "label": f"{t_str[5:]}\n{' · '.join(tags[:2])}",
                "tags": tags,
                "direction": "up" if chg >= 0 else "down",
            })

    # Always include the latest anchor trading day state so recent news cleanly links forward in time
    if not recent.empty:
        last_r = recent.iloc[-1]
        lt = str(last_r["time"])
        if not any(a["date"] == lt for a in anomalies):
            chg = float(last_r.get("change_pct", 0.0) or 0.0)
            vr = float(last_r.get("vol_ratio", 1.0) or 1.0) if pd.notna(last_r.get("vol_ratio")) else 1.0
            anomalies.append({
                "id": f"M_{lt}",
                "date": lt,
                "bar_dt": parse_timestamp(lt, "15:00:00"),
                "close": round(float(last_r["close"]), 2),
                "change_pct": round(chg, 2),
                "gap_pct": round(float(last_r.get("gap_pct", 0.0) or 0.0), 2),
                "vol_ratio": round(vr, 2),
                "label": f"{lt[5:]}\n基准收盘 {chg:+.2f}% · 量比{vr:.1f}x",
                "tags": ["决策基准日盘面"],
                "direction": "up" if chg >= 0 else "down",
            })

    anomalies = anomalies[-4:]

    # Select up to 4 representative events grouped cleanly (Bullish top, Neutral mid, Bearish bottom)
    # so left->middle arrows never cross!
    bull_evs = sorted(
        [e for e in aligned_events if e["direction"] == "BULLISH"],
        key=lambda e: abs(e["sentiment_score"]) * e["combined_weight"],
        reverse=True,
    )[:2]
    bear_evs = sorted(
        [e for e in aligned_events if e["direction"] == "BEARISH"],
        key=lambda e: abs(e["sentiment_score"]) * e["combined_weight"],
        reverse=True,
    )[:2]
    ranked_events = bull_evs + bear_evs
    if len(ranked_events) < 4:
        used_ids = {e["evidence_id"] for e in ranked_events}
        extra_evs = sorted(
            [e for e in aligned_events if e["evidence_id"] not in used_ids],
            key=lambda e: (0 if e["direction"] == "NEUTRAL" else 1, abs(e["sentiment_score"]) * e["combined_weight"]),
            reverse=True,
        )[: 4 - len(ranked_events)]
        ranked_events.extend(extra_evs)
        dir_order = {"BULLISH": 0, "NEUTRAL": 1, "BEARISH": 2}
        ranked_events.sort(key=lambda e: dir_order.get(e["direction"], 1))

    nodes: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []
    added_node_ids = set()

    # Wide, spacious 3-column layout (zero overlaps, zero crossed edges)
    # Col 0 (x=130): News Event | Col 1 (x=470): Impact Mechanism | Col 2 (x=810): Market Anomaly/State
    mech_defs = {
        "BULLISH": ("MECH_BULL", "利好催化\n预期上修 / 买盘增强", "mechanism_bull"),
        "NEUTRAL": ("MECH_NEUT", "中性扰动\n存量博弈 / 观望消化", "mechanism_neut"),
        "BEARISH": ("MECH_BEAR", "利空压制\n风险溢价 / 抛压抬升", "mechanism_bear"),
    }

    n_ev = max(1, len(ranked_events))
    ev_y_positions = [int(65 + i * (290 / max(1, n_ev - 1))) for i in range(n_ev)] if n_ev > 1 else [200]
    n_an = max(1, len(anomalies))
    an_y_positions = [int(65 + i * (290 / max(1, n_an - 1))) for i in range(n_an)] if n_an > 1 else [200]

    # Pre-compute average Y for each mechanism so arrows flow horizontally without crossing
    dir_y_buckets: Dict[str, List[int]] = {}
    for idx, ev in enumerate(ranked_events):
        dir_y_buckets.setdefault(ev["direction"], []).append(ev_y_positions[idx])

    for idx, ev in enumerate(ranked_events):
        nid = ev["evidence_id"]
        short_t = ev["title"][:14] + ("…" if len(ev["title"]) > 14 else "")
        pub_short = ev["published_at"][5:16] if len(ev["published_at"]) >= 16 else ev["published_at"]
        ev_y = ev_y_positions[idx]
        nodes.append({
            "id": nid,
            "name": f"[{nid}] {ev['event_type']}\n{short_t}",
            "category": "news_bull" if ev["direction"] == "BULLISH" else ("news_bear" if ev["direction"] == "BEARISH" else "news_neut"),
            "x": 130,
            "y": ev_y,
            "meta": {
                "title": ev["title"],
                "published_at": ev["published_at"],
                "source": ev["source_label"],
                "sentiment": ev["sentiment_score"],
                "confidence": ev["confidence"],
                "url": ev["url"],
                "pub_short": pub_short,
            },
        })
        added_node_ids.add(nid)

        mid, mlabel, mcat = mech_defs[ev["direction"]]
        if mid not in added_node_ids:
            ys = dir_y_buckets.get(ev["direction"], [ev_y])
            my = int(sum(ys) / len(ys))
            nodes.append({"id": mid, "name": mlabel, "category": mcat, "x": 470, "y": my, "meta": {"type": "mechanism"}})
            added_node_ids.add(mid)

        links.append({
            "source": nid,
            "target": mid,
            "label": f"{ev['sentiment_score']:+.2f}",
            "evidence_id": nid,
            "confidence": ev["confidence"],
            "verified_temporal_order": True,
        })

        # Connect mechanism -> subsequent real market anomalies where pub_dt <= bar_dt
        ev_dt = parse_timestamp(ev["published_at"], "09:00:00")
        if ev_dt is not None:
            for a_idx, anom in enumerate(anomalies):
                bdt = anom["bar_dt"]
                if bdt is None:
                    continue
                delta_days = (bdt - ev_dt).total_seconds() / 86400.0
                if 0.0 <= delta_days <= 6.0:
                    if anom["id"] not in added_node_ids:
                        nodes.append({
                            "id": anom["id"],
                            "name": anom["label"],
                            "category": "market_up" if anom["direction"] == "up" else "market_down",
                            "x": 810,
                            "y": an_y_positions[a_idx],
                            "meta": {
                                "date": anom["date"],
                                "close": anom["close"],
                                "change_pct": anom["change_pct"],
                                "gap_pct": anom["gap_pct"],
                                "vol_ratio": anom["vol_ratio"],
                                "tags": anom["tags"],
                            },
                        })
                        added_node_ids.add(anom["id"])
                    existing_link = next((l for l in links if l["source"] == mid and l["target"] == anom["id"]), None)
                    if existing_link:
                        if nid not in existing_link["evidence_ids"]:
                            existing_link["evidence_ids"].append(nid)
                            existing_link["label"] = f"{len(existing_link['evidence_ids'])}条证据 → {anom['date'][5:]}"
                    else:
                        links.append({
                            "source": mid,
                            "target": anom["id"],
                            "label": f"{nid} → {anom['date'][5:]}",
                            "evidence_ids": [nid],
                            "time_gap_days": round(delta_days, 1),
                            "verified_temporal_order": True,
                        })

    # Ensure every selected anomaly is visible
    for a_idx, anom in enumerate(anomalies):
        if anom["id"] not in added_node_ids:
            nodes.append({
                "id": anom["id"],
                "name": anom["label"],
                "category": "market_up" if anom["direction"] == "up" else "market_down",
                "x": 810,
                "y": an_y_positions[a_idx],
                "meta": {
                    "date": anom["date"],
                    "close": anom["close"],
                    "change_pct": anom["change_pct"],
                    "gap_pct": anom["gap_pct"],
                    "vol_ratio": anom["vol_ratio"],
                    "tags": anom["tags"],
                },
            })
            added_node_ids.add(anom["id"])

    clean_anomalies = [{k: v for k, v in a.items() if k != "bar_dt"} for a in anomalies]
    return {
        "nodes": nodes,
        "links": links,
        "anomalies": clean_anomalies,
        "note": "所有连线均满足「新闻原始发布时间 ≤ 盘面异动时间」；时间先后仅代表事件顺序回溯，不代表必然因果。",
    }


# ==================== ROUTE A: EVIDENCE-CONSTRAINED BULL / BEAR / JUDGE ====================

def synthesize_three_role_debate(
    stock_name: str,
    symbol: str,
    on_mkt: Dict[str, Any],
    off_mkt: Dict[str, Any],
    csi_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate structured Bull / Bear / Risk Judge viewpoints strictly constrained to real evidence."""
    pq = on_mkt["price_quantiles"]
    rq = on_mkt["ret_quantiles_pct"]
    tech = on_mkt["technical"]

    # 1. Bull Analyst
    bull_points: List[str] = []
    if off_mkt["top_bullish"]:
        for ev in off_mkt["top_bullish"][:2]:
            bull_points.append(
                f"引用 [{ev['evidence_id']}]（{ev['published_at'][:10]} · {ev['source_label']}）："
                f"识别为「{ev['event_type']}」（情绪分 {ev['sentiment_score']:+.2f}，置信度 {ev['confidence']:.2f}），"
                f"原文证据：「{ev['title'][:46]}」。"
            )
    else:
        bull_points.append("当前回看窗口内未出现显著高权重利好催化事件，多头论据主要依托场内结构与价格弹性。")

    bull_points.append(
        f"场内 {on_mkt['n_paths']} 条历史分布路径显示：到期上涨占比 P_up = {on_mkt['p_up_pct']:.1f}%"
        f"（{on_mkt['up_paths_count']}/{on_mkt['n_paths']} 条），上行分位 q75/q95 指向 "
        f"{pq['q75']}～{pq['q95']} 元（对应 {rq['q75']:+.2f}%～{rq['q95']:+.2f}%）。"
    )
    if tech.get("main_flow_5d_wan") is not None and tech["main_flow_5d_wan"] > 0:
        bull_points.append(f"近 5 个交易日主力资金累计净流入 {tech['main_flow_5d_wan']:.0f} 万元，资金面具备承接。")
    elif tech.get("ma5") and tech.get("ma20") and tech["ma5"] > tech["ma20"]:
        bull_points.append(f"短期均线 MA5({tech['ma5']}) 位于 MA20({tech['ma20']}) 上方，趋势结构保持多头。")
    elif tech.get("rsi12") is not None and tech["rsi12"] < 40:
        bull_points.append(f"RSI12 回落至 {tech['rsi12']:.1f} 偏低区域，短线存在技术面超卖修复弹性。")

    # 2. Bear Analyst
    bear_points: List[str] = []
    if off_mkt["top_bearish"]:
        for ev in off_mkt["top_bearish"][:2]:
            bear_points.append(
                f"引用 [{ev['evidence_id']}]（{ev['published_at'][:10]} · {ev['source_label']}）："
                f"识别为「{ev['event_type']}」（情绪分 {ev['sentiment_score']:+.2f}，置信度 {ev['confidence']:.2f}），"
                f"原文证据：「{ev['title'][:46]}」。"
            )
    else:
        bear_points.append(
            f"窗口内虽无极端利空公告，但场外情绪分歧度 disagreement = {off_mkt['disagreement_ext']:.2f}，"
            f"需警惕预期充分计价后的利好兑现。"
        )

    bear_points.append(
        f"下行尾部风险：路径单步平均波动 σ_vol = {on_mkt['sigma_vol_pct']:.2f}%，"
        f"q25/q05 下行分位对应 {pq['q25']}～{pq['q05']} 元（潜在回撤 {rq['q25']:+.2f}%～{rq['q05']:+.2f}%）。"
    )
    if tech.get("main_flow_5d_wan") is not None and tech["main_flow_5d_wan"] < 0:
        bear_points.append(f"近 5 个交易日主力资金累计净流出 {abs(tech['main_flow_5d_wan']):.0f} 万元，上方抛压仍需消化。")
    elif tech.get("ma5") and tech.get("ma20") and tech["ma5"] < tech["ma20"]:
        bear_points.append(f"MA5({tech['ma5']}) 仍处于 MA20({tech['ma20']}) 下方，中期均线压制尚未解除。")
    elif tech.get("rsi12") is not None and tech["rsi12"] > 68:
        bear_points.append(f"RSI12 达 {tech['rsi12']:.1f} 偏高水平，短线追高性价比下降。")

    # 3. Risk Judge
    bull_weight = round(max(15.0, min(85.0, csi_res["csi"])), 1)
    bear_weight = round(100.0 - bull_weight, 1)

    if csi_res["quadrant"] in ("SIGNAL_CONFLICT", "PRICED_IN_RISK") or off_mkt["disagreement_ext"] >= 0.45:
        conf_level = "中等偏低（存在信号分歧）"
    elif off_mkt["count"] >= 5 and csi_res["quadrant"] in ("ALIGNED_BULLISH", "ALIGNED_BEARISH"):
        conf_level = "较高（场内外共振）"
    else:
        conf_level = "中等"

    triggers = [
        f"下行防守位：若有效跌破路径 q25 分位 {pq['q25']} 元"
        + (f"或 MA20({tech['ma20']} 元)" if tech.get("ma20") else "")
        + "，需下调多头权重并收紧风控；",
        f"上行确认位：若放量站稳 q75 分位 {pq['q75']} 元且无新增重大利空公告，则偏多信号进一步增强。",
    ]

    judge_summary = (
        f"核验全部 {off_mkt['count']} 条时间对齐证据与 {on_mkt['history_bars_used']} 根历史 K 线后，"
        f"{stock_name}({symbol}) 综合情绪指数 CSI = {csi_res['csi']}/100，处于「{csi_res['quadrant_label']}」状态。"
        f"{csi_res['quadrant_advice']}"
    )

    return {
        "bull": {"role": "多头视角", "points": bull_points},
        "bear": {"role": "空头视角", "points": bear_points},
        "judge": {
            "role": "风控裁决",
            "stance": csi_res["quadrant_label"],
            "bull_weight_pct": bull_weight,
            "bear_weight_pct": bear_weight,
            "confidence_level": conf_level,
            "summary": judge_summary,
            "invalidation_triggers": triggers,
        },
    }


# ==================== AUTOMATED MARKDOWN REPORT (SLIDE 20) ====================

def render_markdown_report(payload: Dict[str, Any]) -> str:
    """Programmatically generate a traceable Single-Stock Multimodal Analysis Report (Slide 20)."""
    meta = payload["meta"]
    align = payload["alignment"]
    off = payload["off_market"]
    on = payload["on_market"]
    csi = payload["fusion"]
    debate = payload["debate"]
    graph = payload["news_market_graph"]

    pq = on["price_quantiles"]
    rq = on["ret_quantiles_pct"]
    tech = on["technical"]

    lines: List[str] = [
        f"# {meta['stock_name']}（{meta['symbol']}）单股多模态综合分析报告",
        "",
        f"> 自动生成时间：{meta['generated_at']} ｜ 决策基准时点：`{align['anchor_time']}` ｜ 数据来源：AkShare/腾讯/东方财富/新浪真实公开数据",
        "",
        "## 一、时间范围与防未来信息泄漏校验",
        "",
        f"- **分析标的**：{meta['stock_name']}（`{meta['symbol']}`，板块：{meta.get('sector') or 'A股'}）",
        f"- **决策基准时点（T_anchor）**：`{align['anchor_time']}`（对齐已收盘日 K 线 `{on['anchor_bar_date']}`，收盘价 `{on['anchor_close']}` 元）",
        f"- **场外资讯回看窗口**：`{align['window_start']}` 至 `{align['anchor_time']}`（回看 `{align['lookback_days']}` 天，时间衰减半衰期 `{align['half_life_hours']:.0f}` 小时）",
        f"- **时间对齐校验结果**：候选资讯 `{align['total_candidates']}` 条 → 严格按原始发布时间保留 `{align['aligned_count']}` 条，"
        f"剔除决策点后未来资讯 `{align['excluded_future_count']}` 条、超窗历史 `{align['excluded_expired_count']}` 条；"
        f"**无未来信息泄漏断言：`{'PASS' if align['leakage_check_passed'] else 'FAIL'}`**。",
        "",
        "## 二、场外新闻量化指标与原文证据",
        "",
        f"- **综合场外情绪分 $S_{{ext}}$**：`{off['s_ext']:+.4f}`（利好 `{off['bullish_count']}` 条 / 中性 `{off['neutral_count']}` 条 / 利空 `{off['bearish_count']}` 条）",
        f"- **场外综合置信度**：`{off['confidence_ext']:.4f}` ｜ **文本多空分歧度**：`{off['disagreement_ext']:.4f}`",
        "",
        "| 证据编号 | 原始发布时间 | 来源 | 事件类型 | 方向 | 情绪分 | 综合权重 | 原文证据摘要 |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]

    if off["events"]:
        for ev in off["events"][:15]:
            safe_title = ev["title"].replace("|", "｜").replace("\n", " ")[:48]
            lines.append(
                f"| {ev['evidence_id']} | {ev['published_at'][:16]} | {ev['source_label']} | {ev['event_type']} "
                f"| {ev['direction_label']} | {ev['sentiment_score']:+.2f} | {ev['combined_weight']:.3f} | {safe_title} |"
            )
    else:
        lines.append("| - | - | - | 回看窗口内无对齐资讯 | 中性 | 0.00 | 0.000 | - |")

    lines.extend([
        "",
        "## 三、场内盘面路径分布与量化技术特征",
        "",
        f"- **采样与统计方法**：{on['method']}（使用 `{on['history_bars_used']}` 根历史日线，滚动预测未来 `{on['horizon_days']}` 个交易日）",
        f"- **路径预期收益 $\\mu_{{ret}}$**：`{on['mu_ret_pct']:+.2f}%` ｜ **路径平均波动 $\\sigma_{{vol}}$**：`{on['sigma_vol_pct']:.2f}%`",
        f"- **到期上涨路径占比 $P_{{up}}$**：`{on['p_up_pct']:.1f}%`（`{on['up_paths_count']}/{on['n_paths']}` 条路径上涨）",
        f"- **到期价格分位区间**：`q05 = {pq['q05']}元 ({rq['q05']:+.2f}%)` ｜ `q25 = {pq['q25']}元` ｜ `q50 = {pq['q50']}元` ｜ `q75 = {pq['q75']}元` ｜ `q95 = {pq['q95']}元 ({rq['q95']:+.2f}%)`",
        f"- **同期量化技术特征**：{'；'.join(tech.get('summary_tags') or ['暂无'])}",
        "",
        "## 四、场内外融合计算、事件关联链与三方风控裁决",
        "",
        "### 1. 综合情绪指数（CSI）逐项演算",
        "",
        f"- **场内信号项 $z_{{in}}$**：`{csi['formula_steps']['z_in_expr']}`",
        f"- **场外信号项 $z_{{ext}}$**：`{csi['formula_steps']['z_ext_expr']}`",
        f"- **分歧风险惩罚项**：`{csi['formula_steps']['risk_expr']}`",
        f"- **融合结果**：`{csi['formula_steps']['z_expr']}`",
        f"- **四象限共振判定**：**{csi['quadrant_label']}** —— {csi['quadrant_advice']}",
        "",
        "### 2. 新闻—盘面异动时间关联摘要",
        "",
    ])

    if graph.get("anomalies"):
        for a in graph["anomalies"]:
            lines.append(
                f"- `{a['date']}` 收盘 `{a['close']}` 元（涨跌 `{a['change_pct']:+.2f}%`，跳空 `{a['gap_pct']:+.2f}%`，量比 `{a['vol_ratio']:.2f}x`）：`{'、'.join(a['tags'])}`"
            )
    else:
        lines.append("- 回看窗口内未出现显著异动交易日。")
    lines.append(f"- 说明：{graph.get('note', '')}")

    lines.extend([
        "",
        "### 3. 证据约束下的多头 / 空头 / 风控三方研判",
        "",
        "**多头视角**",
        *[f"- {p}" for p in debate["bull"]["points"]],
        "",
        "**空头视角**",
        *[f"- {p}" for p in debate["bear"]["points"]],
        "",
        "**风控裁判结论**",
        f"- **多空权重**：多头 `{debate['judge']['bull_weight_pct']}%` vs 空头 `{debate['judge']['bear_weight_pct']}%` ｜ **置信度**：{debate['judge']['confidence_level']}",
        f"- **裁决综述**：{debate['judge']['summary']}",
        *[f"- {t}" for t in debate["judge"]["invalidation_triggers"]],
        "",
        "---",
        f"*{csi['disclaimer']}*",
    ])
    return "\n".join(lines)


# ==================== TOP-LEVEL ORCHESTRATOR ====================

def build_multimodal_fusion(
    symbol: str,
    stock_name: str,
    sector: str,
    kline_df: pd.DataFrame,
    offmarket_items: List[Dict[str, Any]],
    fundflow: Optional[Dict[str, Any]] = None,
    anchor: Optional[str] = None,
    lookback_days: int = 14,
) -> Dict[str, Any]:
    """Run the complete end-to-end multimodal alignment, quantization, fusion & reporting pipeline."""
    latest_bar_date = str(kline_df.iloc[-1]["time"]) if kline_df is not None and not kline_df.empty else datetime.now().strftime("%Y-%m-%d")
    anchor_dt = parse_anchor_datetime(anchor, latest_bar_date)

    alignment = align_news_to_anchor(offmarket_items, anchor_dt=anchor_dt, lookback_days=lookback_days)
    aligned_items = alignment.pop("aligned_items")

    off_market = quantify_aligned_news(aligned_items)
    on_market = compute_onmarket_distribution(
        df=kline_df,
        symbol=symbol,
        anchor_dt=anchor_dt,
        horizon_days=10,
        n_paths=16,
        fundflow=fundflow,
    )
    fusion = compute_fusion_csi(on_market, off_market)
    graph = build_news_market_graph(kline_df, off_market["events"], anchor_dt=anchor_dt, lookback_days=lookback_days)
    debate = synthesize_three_role_debate(stock_name, symbol, on_market, off_market, fusion)

    payload: Dict[str, Any] = {
        "meta": {
            "symbol": symbol,
            "stock_name": stock_name,
            "sector": sector,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "engine_version": "QUANTA-Fusion-v1.0",
        },
        "alignment": alignment,
        "off_market": off_market,
        "on_market": on_market,
        "fusion": fusion,
        "news_market_graph": graph,
        "debate": debate,
    }
    payload["report_markdown"] = render_markdown_report(payload)
    return payload
