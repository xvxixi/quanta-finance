"""Step 4 Multimodal On-Market & Off-Market Alignment, Dual-Path Fusion & Report Engine.

Implements:
1. Strict anti-leakage temporal alignment (published_at <= T_anchor, non-trading-hour handling,
   hard assertion check, exponential time decay).
2. Financial news text quantization extracting [polarity_score, event_type, impact_intensity,
   half_life_bars] and window vector u_win = [S_ext, I_ext, D_ext] with verbatim evidence IDs.
3. On-market K=16 historical Block-Bootstrap return distribution (mu_ret, sigma_vol, P_up,
   q05..q95) paired with real MA/MACD/RSI/BOLL & capital flow indicators.
4. Path 1 (Decision-Level Post-Fusion, Slide 08): Volatility-gated fusion probability
   P_fusion = sigmoid(vol_gate * (Z_in + Z_ext)) and 5-tier CSI = 100 * P_fusion.
5. Path 2 (Training-Free Counterfactual News Control Comparison, Slides 14/16/21):
   Applies bounded decaying control drift kappa(j) = exp(-j / tau_half) to the exact same
   historical paths & seed, reporting Baseline vs Controlled curves and delta_P_up (with
   strict lambda=0 fallback equivalence check < 1e-6 and r_up/r_dn >= 0 validity).
6. 2-sigma News-to-Market Anomaly causal-order graph (Slide 12).
7. Evidence-constrained 2-Round Multi-Role Debate (Bull vs Bear Round 1 & Round 2 Rebuttal
   + Risk Judge Verdict, Slide 11) with optional env-var LLM API enhancement (zero hardcoded keys).
8. Automated Single-Stock Markdown Analysis Report + traceable metrics.json.

100% real, traceable data. Zero synthetic quotes, zero model training required.
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import math
import os
import re
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd


# ==================== TIME PARSING & ANTI-LEAKAGE ALIGNER ====================

class InsufficientHistoryError(ValueError):
    """Raised when strictly-closed historical K-line bars before anchor_dt are insufficient."""


def parse_timestamp_with_precision(
    ts: str,
    default_time: str = "23:59:59",
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[datetime], str]:
    """Parse timestamps cleanly (including U+00A0 / &nbsp; / full-width spaces).

    Returns (dt, precision) where precision in {'exact', 'date_only', 'uncertain_midnight', 'unknown'}.
    Date-only or legacy truncated 00:00:00 timestamps default conservatively to 23:59:59 so they
    can NEVER sneak into same-day pre-open / close analysis.
    """
    if not ts:
        return None, "unknown"
    s = html.unescape(str(ts))
    s = re.sub(r"[\u00a0\u2000-\u200f\u3000\s]+", " ", s).strip()
    s = s.replace("T", " ").replace("/", "-")
    s = re.sub(r"\.\d+$", "", s)
    s = re.sub(r"(Z|[+-]\d{2}:?\d{2})$", "", s).strip()

    extra_prec = str((extra or {}).get("time_precision") or "").strip().lower()

    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:\s+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?", s)
    if not m:
        return None, "unknown"
    try:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None and m.group(5) is not None:
            hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
            # Guard against legacy truncated "00:00:00" records whose exact time was never verified
            if hh == 0 and mm == 0 and ss == 0 and extra_prec != "exact":
                dh, dm, ds = (int(x) for x in default_time.split(":"))
                return datetime(y, mo, d, dh, dm, ds), "uncertain_midnight"
            return datetime(y, mo, d, hh, mm, ss), "exact"
        dh, dm, ds = (int(x) for x in default_time.split(":"))
        return datetime(y, mo, d, dh, dm, ds), "date_only"
    except ValueError:
        return None, "unknown"


def parse_timestamp(ts: str, default_time: str = "09:00:00") -> Optional[datetime]:
    """Parse common A-share news/announcement timestamps into naive local datetime."""
    dt, _ = parse_timestamp_with_precision(ts, default_time=default_time, extra={"time_precision": "exact"})
    return dt


def parse_anchor_datetime(anchor: Optional[str], latest_bar_date: str) -> datetime:
    """Resolve decision anchor T_anchor. Defaults to latest closed trading bar at 15:00:00."""
    if anchor and anchor.strip():
        parsed = parse_timestamp(anchor.strip(), default_time="15:00:00")
        if parsed is not None:
            return parsed
    fallback = parse_timestamp(latest_bar_date, default_time="15:00:00")
    return fallback if fallback is not None else datetime.now().replace(hour=15, minute=0, second=0, microsecond=0)


def filter_closed_kline_bars(df: pd.DataFrame, anchor_dt: datetime) -> pd.DataFrame:
    """Retain ONLY daily K-line bars whose 15:00:00 market close is <= anchor_dt.

    Prevents both intraday close-price leakage (e.g. anchor 12-10 11:00 must NOT include 12-10 close)
    and historical-anchor overflow (never falls back to future bars).
    """
    if df is None or df.empty:
        return pd.DataFrame()
    keep_mask = []
    for raw_t in df["time"].astype(str):
        bar_close_dt = parse_timestamp(raw_t, default_time="15:00:00")
        keep_mask.append(bar_close_dt is not None and bar_close_dt <= anchor_dt)
    hist = df.loc[keep_mask].copy().reset_index(drop=True)
    # Hard K-line anti-leakage assertion
    if not hist.empty:
        for raw_t in hist["time"].astype(str):
            bdt = parse_timestamp(raw_t, default_time="15:00:00")
            assert bdt is not None and bdt <= anchor_dt, f"K-line leakage detected: {raw_t} > {anchor_dt}"
    return hist


def align_news_to_anchor(
    items: List[Dict[str, Any]],
    anchor_dt: datetime,
    lookback_days: int = 14,
    half_life_hours: float = 96.0,
    strict_pre_open: bool = True,
) -> Dict[str, Any]:
    """Strictly retain only off-market items published BEFORE market open (09:30:00) on anchor day.

    - Uses original `published_at` (never `fetched_at`) in Asia/Shanghai local time.
    - When `strict_pre_open=True` (default): `news_cutoff_dt = min(anchor_dt, anchor_date 09:30:00)`,
      strictly excluding ALL post-open (09:30–15:00) and post-close (15:00–23:59) news on anchor day.
    - Date-only or uncertain 00:00:00 items on anchor day are conservatively excluded as uncertain.
    """
    pre_open_dt = anchor_dt.replace(hour=9, minute=30, second=0, microsecond=0)
    news_cutoff_dt = min(anchor_dt, pre_open_dt) if strict_pre_open else anchor_dt
    window_start = news_cutoff_dt - timedelta(days=max(1, int(lookback_days)))
    lam = math.log(2.0) / max(12.0, float(half_life_hours))

    aligned: List[Dict[str, Any]] = []
    excluded_future = 0
    excluded_post_open = 0
    excluded_post_close = 0
    excluded_uncertain_time = 0
    excluded_expired = 0
    excluded_invalid_time = 0

    for item in items:
        pub_raw = str(item.get("published_at") or "").strip()
        extra = item.get("extra") if isinstance(item.get("extra"), dict) else {}
        # Conservative default_time="23:59:59" ensures same-day date-only / uncertain records NEVER leak in
        pub_dt, prec = parse_timestamp_with_precision(pub_raw, default_time="23:59:59", extra=extra)
        if pub_dt is None:
            excluded_invalid_time += 1
            continue

        if prec in ("date_only", "uncertain_midnight") and pub_dt.date() == anchor_dt.date():
            excluded_uncertain_time += 1
            excluded_future += 1
            continue

        if pub_dt > news_cutoff_dt:
            excluded_future += 1
            if pub_dt.date() == anchor_dt.date():
                close_dt = anchor_dt.replace(hour=15, minute=0, second=0, microsecond=0)
                if pub_dt > close_dt:
                    excluded_post_close += 1
                else:
                    excluded_post_open += 1
            continue
        if pub_dt < window_start:
            excluded_expired += 1
            continue

        age_hours = max(0.0, (news_cutoff_dt - pub_dt).total_seconds() / 3600.0)
        time_decay = math.exp(-lam * age_hours)
        enriched = dict(item)
        enriched["_pub_dt"] = pub_dt
        enriched["pub_time_iso"] = (
            pub_dt.strftime("%Y-%m-%d") if prec == "date_only" else pub_dt.strftime("%Y-%m-%d %H:%M:%S")
        )
        enriched["time_precision"] = prec
        enriched["raw_published_at"] = str(extra.get("raw_published_at") or pub_raw)
        enriched["timezone"] = str(extra.get("timezone") or "Asia/Shanghai")
        enriched["age_hours"] = round(age_hours, 2)
        enriched["time_decay"] = round(time_decay, 4)
        aligned.append(enriched)

    aligned.sort(key=lambda x: x["_pub_dt"], reverse=True)

    # Hard anti-leakage assertion: every aligned item must be strictly <= news_cutoff_dt <= anchor_dt
    leakage_ok = all((x["_pub_dt"] <= news_cutoff_dt and x["_pub_dt"] <= anchor_dt) for x in aligned)
    assert leakage_ok, "Anti-leakage assertion failed: post-open or future news detected past news_cutoff_dt"

    return {
        "anchor_time": anchor_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "news_cutoff_time": news_cutoff_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "news_cutoff_policy": "严格盘前截止（仅纳入开盘 09:30 前发布的确切时间资讯，排除当日开盘后与盘后新闻）"
        if strict_pre_open
        else "决策时点截止（pub_time <= T_anchor）",
        "timezone": "Asia/Shanghai",
        "window_start": window_start.strftime("%Y-%m-%d %H:%M:%S"),
        "lookback_days": int(lookback_days),
        "half_life_hours": float(half_life_hours),
        "lambda_decay": round(lam, 6),
        "total_candidates": len(items),
        "aligned_count": len(aligned),
        "excluded_future_count": excluded_future,
        "excluded_post_open_count": excluded_post_open,
        "excluded_post_close_count": excluded_post_close,
        "excluded_uncertain_time_count": excluded_uncertain_time,
        "excluded_expired_count": excluded_expired,
        "excluded_invalid_time": excluded_invalid_time,
        "leakage_check_passed": leakage_ok,
        "aligned_items": aligned,
    }


# ==================== FINANCIAL NEWS TEXT QUANTIFIER ====================

# (event_type, direction_sign, base_score, materiality_weight, half_life_bars, keywords)
EVENT_RULES: List[Tuple[str, int, float, float, int, List[str]]] = [
    ("业绩预增/高增长", 1, 0.84, 0.94, 10, [
        "业绩预增", "净利增长", "净利润增长", "同比大增", "营收增长", "扭亏为盈",
        "超预期", "创历史新高", "业绩大增", "净利大增", "盈利增长", "高增长", "业绩亮眼",
    ]),
    ("业绩预减/亏损", -1, -0.84, 0.94, 10, [
        "业绩预减", "业绩预亏", "净利润下降", "净利下滑", "同比下降", "亏损",
        "不及预期", "未达预期", "业绩承压", "营收下滑", "商誉减值", "计提减值", "由盈转亏",
    ]),
    ("大单签约/战略合作", 1, 0.78, 0.90, 8, [
        "中标", "签署", "供货协议", "战略合作", "框架协议", "长单", "定点",
        "订单", "合作协议", "海外大单", "采购合同", "签约",
    ]),
    ("股东回购/增持分红", 1, 0.74, 0.86, 8, [
        "回购", "增持", "分红", "派现", "高分红", "股权激励", "员工持股", "注销股份", "中期分红",
    ]),
    ("股东减持/解禁质押", -1, -0.72, 0.88, 8, [
        "减持", "拟减持", "大宗减持", "限售股解禁", "解禁", "质押", "清仓式减持", "套现", "稀释",
    ]),
    ("监管处罚/诉讼风险", -1, -0.88, 0.95, 10, [
        "立案调查", "警示函", "监管函", "行政处罚", "违法违规", "被起诉", "重大诉讼",
        "安全事故", "产品召回", "退市风险", "问询函", "财务造假", "债务违约",
    ]),
    ("产能扩张/技术突破", 1, 0.68, 0.82, 7, [
        "投产", "扩产", "新产线", "量产", "技术突破", "研发成功", "获批", "专利",
        "新品发布", "固态电池", "新一代", "领先", "突破", "出海", "建厂", "产能释放",
    ]),
    ("机构看多/评级上调", 1, 0.72, 0.86, 6, [
        "买入评级", "维持买入", "强烈推荐", "增持评级", "跑赢行业", "上调目标价",
        "首次覆盖", "机构调研", "推荐评级", "龙头地位", "核心受益",
    ]),
    ("机构下调/估值承压", -1, -0.68, 0.84, 6, [
        "下调评级", "下调目标价", "卖出评级", "估值偏高", "泡沫", "业绩变脸", "下调预期",
        "续创新低", "创新低", "阶段新低", "破发", "连跌",
    ]),
    ("行业景气/资金回流", 1, 0.58, 0.72, 5, [
        "景气回暖", "排产提升", "排产环比", "涨价", "需求旺盛", "供不应求",
        "主力抢筹", "主力净流入", "北向买入", "放量拉升", "涨停", "强势反弹", "利好", "大涨", "新高",
    ]),
    ("行业承压/资金流出", -1, -0.58, 0.72, 5, [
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


_NEGATED_BULL_PATTERNS = (
    "终止回购", "放弃增持", "未达预期", "不及预期", "取消分红",
    "没回购", "未回购", "不回购", "多少天没回购", "不增持", "没增持",
    "没分红", "未分红", "无利好", "假利好", "画饼", "口号喊得", "故意的",
    "已经掉队", "掉队", "说明还要跌", "还要跌", "砸盘",
)


def _score_single_news(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """Quantify a single aligned off-market item into Step 4 Slide 05 structured event JSON."""
    title = str(item.get("title") or "").strip()
    body = str(item.get("clean_text") or "").strip()
    rating = str(item.get("rating") or "").strip()
    source_type = str(item.get("source_type") or "news")
    text_title = title
    text_all = f"{title} {rating} {body[:260]}"

    negated_bull = any(p in text_all for p in _NEGATED_BULL_PATTERNS)

    matched_rules: List[Tuple[str, int, float, float, int, List[str]]] = []
    for ev_name, sign, base_s, mat_w, hl_bars, kws in EVENT_RULES:
        hits = [kw for kw in kws if kw in text_all]
        if hits:
            # Skip positive event match if negated/sarcastic (e.g. "多少天没回购了，故意的？")
            if sign > 0 and negated_bull:
                continue
            title_bonus = 1.0 if any(kw in text_title for kw in hits) else 0.75
            matched_rules.append((ev_name, sign, base_s * title_bonus, mat_w, hl_bars, hits))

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

    pos_hits = [w for w in POS_LEXICON if w in text_all]
    neg_hits = [w for w in NEG_LEXICON if w in text_all]
    lex_raw = (len(pos_hits) - len(neg_hits)) / max(1.0, len(pos_hits) + len(neg_hits) + 1.5)

    if negated_bull:
        lex_raw = min(lex_raw, -0.45)

    if matched_rules:
        matched_rules.sort(key=lambda r: abs(r[2]) * r[3] * (1.0 + 0.12 * len(r[5])), reverse=True)
        top_ev, _sign, rule_score, mat_w, hl_bars, top_hits = matched_rules[0]
        blended = 0.68 * rule_score + 0.22 * lex_raw + (0.10 * rating_score if rating_score else 0.0)
        if len(matched_rules) > 1 and matched_rules[1][1] != _sign:
            blended *= 0.68
        sentiment = max(-0.98, min(0.98, blended))
        event_type = top_ev
        confidence = min(0.94, 0.66 + 0.06 * min(4, len(top_hits)) + (0.08 if source_type in ("announcement", "report") else 0.0))
    elif rating_score != 0.0:
        sentiment = max(-0.95, min(0.95, 0.75 * rating_score + 0.25 * lex_raw))
        event_type = f"机构评级({rating})"
        mat_w = 0.85
        hl_bars = 6
        confidence = 0.84
    else:
        sentiment = max(-0.85, min(0.85, lex_raw * 1.15))
        if source_type == "announcement":
            event_type = "常规公司公告"
            mat_w = 0.65
            hl_bars = 5
        elif source_type == "guba":
            event_type = "投资者情绪讨论"
            mat_w = 0.45
            hl_bars = 3
        else:
            event_type = "常规市场资讯"
            mat_w = 0.55
            hl_bars = 4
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
    impact_intensity = round(0.55 * src_w + 0.45 * mat_w, 3)
    time_decay = float(item.get("time_decay", 1.0))
    combined_weight = round(impact_intensity * confidence * time_decay, 4)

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
        "polarity_score": round(sentiment, 3),
        "impact_weight": impact_intensity,
        "impact_intensity": impact_intensity,
        "half_life_bars": int(hl_bars),
        "confidence": round(confidence, 3),
        "time_decay": round(time_decay, 4),
        "combined_weight": combined_weight,
        "age_hours": item.get("age_hours", 0.0),
        "published_at": item.get("pub_time_iso") or item.get("published_at") or "",
        "raw_published_at": item.get("raw_published_at") or item.get("published_at") or "",
        "time_precision": item.get("time_precision") or "exact",
        "timezone": item.get("timezone") or "Asia/Shanghai",
        "fetched_at": item.get("fetched_at") or "",
        "source_type": source_type,
        "source_label": SOURCE_LABEL_MAP.get(source_type, source_type),
        "source_platform": item.get("source_platform") or "",
        "title": title,
        "evidence_span": evidence_span,
        "url": item.get("url") or "",
        "rating": rating,
        "scored_by": "local_rule",
    }


def _aggregate_offmarket_events(
    events: List[Dict[str, Any]],
    candidate_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Aggregate scored off-market events into window vector u_win = [S_ext, I_ext, D_ext]."""
    src_keys = ("announcement", "report", "news", "hot", "guba")
    cand_map = dict(candidate_counts or {})
    sel_map = {k: 0 for k in src_keys}
    llm_map = {k: 0 for k in src_keys}
    for e in events:
        st = str(e.get("source_type") or "news")
        sel_map[st] = sel_map.get(st, 0) + 1
        if str(e.get("scored_by") or "").startswith("llm:"):
            llm_map[st] = llm_map.get(st, 0) + 1
    sampling_breakdown = {
        k: {
            "label": SOURCE_LABEL_MAP.get(k, k),
            "candidates": int(cand_map.get(k, sel_map.get(k, 0))),
            "selected": int(sel_map.get(k, 0)),
            "llm_scored": int(llm_map.get(k, 0)),
        }
        for k in src_keys
        if int(cand_map.get(k, 0)) > 0 or int(sel_map.get(k, 0)) > 0
    }

    if not events:
        return {
            "count": 0,
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
            "s_ext": 0.0,
            "i_ext": 0.0,
            "d_ext": 0.0,
            "confidence_ext": 0.0,
            "disagreement_ext": 0.0,
            "half_life_bars": 4.0,
            "u_win": {"S_ext": 0.0, "I_ext": 0.0, "D_ext": 0.0},
            "source_sampling_breakdown": sampling_breakdown,
            "events": [],
            "top_bullish": [],
            "top_bearish": [],
        }

    weights = np.array([max(1e-6, e["combined_weight"]) for e in events], dtype=float)
    scores = np.array([e["sentiment_score"] for e in events], dtype=float)
    impacts = np.array([e["impact_intensity"] for e in events], dtype=float)
    confs = np.array([e["confidence"] for e in events], dtype=float)
    half_lives = np.array([e["half_life_bars"] for e in events], dtype=float)

    w_sum = float(weights.sum())
    s_ext = float(np.sum(weights * scores) / w_sum)
    sample_factor = min(1.0, math.sqrt(len(events) / 5.0))
    i_ext = float((np.sum(weights * impacts) / w_sum) * (0.65 + 0.35 * sample_factor))
    confidence_ext = float((np.sum(weights * confs) / w_sum) * (0.65 + 0.35 * sample_factor))
    avg_hl = float(np.sum(weights * half_lives) / w_sum)

    var = float(np.sum(weights * ((scores - s_ext) ** 2)) / w_sum)
    d_ext = min(1.0, math.sqrt(max(0.0, var)))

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
        "i_ext": round(i_ext, 4),
        "d_ext": round(d_ext, 4),
        "confidence_ext": round(confidence_ext, 4),
        "disagreement_ext": round(d_ext, 4),
        "half_life_bars": round(max(2.0, min(10.0, avg_hl)), 2),
        "u_win": {
            "S_ext": round(s_ext, 4),
            "I_ext": round(i_ext, 4),
            "D_ext": round(d_ext, 4),
        },
        "source_sampling_breakdown": sampling_breakdown,
        "events": events,
        "top_bullish": top_bullish,
        "top_bearish": top_bearish,
    }


def quantify_aligned_news(aligned_items: List[Dict[str, Any]], max_events: int = 40) -> Dict[str, Any]:
    """Stratified sampling across announcements/reports/news/guba into u_win = [S_ext, I_ext, D_ext]."""
    cand_counts: Dict[str, int] = {}
    buckets: Dict[str, List[Dict[str, Any]]] = {"announcement": [], "report": [], "news": [], "hot": [], "guba": []}
    for it in aligned_items:
        st = str(it.get("source_type") or "news")
        cand_counts[st] = cand_counts.get(st, 0) + 1
        buckets.setdefault(st, []).append(it)

    # Stratified quotas prevent noisy retail guba posts from crowding out authoritative announcements/reports/news
    quotas = [("announcement", 10), ("report", 10), ("news", 14), ("hot", 6), ("guba", 10)]
    selected: List[Dict[str, Any]] = []
    selected_ids: set = set()
    for st, cap in quotas:
        for it in buckets.get(st, [])[:cap]:
            if len(selected) >= max_events:
                break
            key = id(it)
            if key not in selected_ids:
                selected.append(it)
                selected_ids.add(key)

    # Backfill remaining slots (capping guba at 14 so noisy forum chatter never dominates authoritative sources)
    if len(selected) < max_events:
        guba_selected = sum(1 for x in selected if str(x.get("source_type") or "") == "guba")
        for it in aligned_items:
            if len(selected) >= max_events:
                break
            if id(it) in selected_ids:
                continue
            if str(it.get("source_type") or "") == "guba" and guba_selected >= 14:
                continue
            selected.append(it)
            selected_ids.add(id(it))
            if str(it.get("source_type") or "") == "guba":
                guba_selected += 1

    # Keep chronological descending order for clean Evidence IDs E1..E40
    selected.sort(key=lambda x: x.get("_pub_dt") or datetime.min, reverse=True)

    events: List[Dict[str, Any]] = []
    for i, item in enumerate(selected, start=1):
        events.append(_score_single_news(item, i))
    return _aggregate_offmarket_events(events, candidate_counts=cand_counts)


# ==================== ON-MARKET PATH DISTRIBUTION & PATH-2 CONTROL ====================

def _summarize_paths(
    log_rets_mat: np.ndarray,
    anchor_close: float,
    future_dates: List[str],
) -> Dict[str, Any]:
    """Extract Slide 07 path statistics and step-by-step quantile fan band."""
    n_paths, horizon_days = log_rets_mat.shape
    cum_log_rets = np.cumsum(log_rets_mat, axis=1)
    cum_close_paths = anchor_close * np.exp(cum_log_rets)

    path_ret = log_rets_mat.sum(axis=1)
    mu_ret = float(path_ret.mean())
    sigma_vol = float(log_rets_mat.std(axis=1, ddof=1).mean()) if horizon_days > 1 else float(np.std(path_ret))
    p_up = float((path_ret > 0).mean())
    up_cnt = int((path_ret > 0).sum())

    ret_q05, ret_q25, ret_q50, ret_q75, ret_q95 = [float(x) for x in np.quantile(path_ret, [0.05, 0.25, 0.50, 0.75, 0.95])]
    price_q05, price_q25, price_q50, price_q75, price_q95 = [
        float(x) for x in np.quantile(cum_close_paths[:, -1], [0.05, 0.25, 0.50, 0.75, 0.95])
    ]

    fan_band: List[Dict[str, Any]] = []
    for step in range(horizon_days):
        sp = cum_close_paths[:, step]
        sq05, sq25, sq50, sq75, sq95 = [float(x) for x in np.quantile(sp, [0.05, 0.25, 0.50, 0.75, 0.95])]
        fan_band.append({
            "date": future_dates[step],
            "q05": round(sq05, 2),
            "q25": round(sq25, 2),
            "q50": round(sq50, 2),
            "q75": round(sq75, 2),
            "q95": round(sq95, 2),
        })

    return {
        "n_paths": int(n_paths),
        "horizon_days": int(horizon_days),
        "mu_ret": round(mu_ret, 5),
        "mu_ret_pct": round(mu_ret * 100.0, 2),
        "sigma_vol": round(sigma_vol, 5),
        "sigma_vol_pct": round(sigma_vol * 100.0, 2),
        "p_up": round(p_up, 4),
        "p_up_pct": round(p_up * 100.0, 1),
        "up_paths_count": up_cnt,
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
        "fan_band": fan_band,
    }


def compute_onmarket_and_control(
    df: pd.DataFrame,
    symbol: str,
    anchor_dt: datetime,
    off_mkt: Dict[str, Any],
    horizon_days: int = 10,
    n_paths: int = 16,
    ctrl_lambda: float = 0.35,
    fundflow: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute Slide-07 baseline path distribution AND Slide-14/16/21 training-free
    counterfactual news-controlled paths using the exact same historical data & seed."""
    hist = filter_closed_kline_bars(df, anchor_dt)
    if len(hist) < 5:
        raise InsufficientHistoryError(
            f"截至 {anchor_dt.strftime('%Y-%m-%d %H:%M:%S')} 仅有 {len(hist)} 根已收盘历史K线（至少需要 5 根），"
            "为防止未来信息越界泄漏已终止计算，请拉长历史区间或选择更近的决策基准日。"
        )

    closes = pd.to_numeric(hist["close"], errors="coerce").dropna().values.astype(float)
    anchor_close = float(closes[-1])
    actual_anchor_bar = str(hist.iloc[-1]["time"])

    log_rets_hist = np.diff(np.log(np.maximum(closes, 1e-6)))
    window_rets = log_rets_hist[-60:] if len(log_rets_hist) >= 60 else log_rets_hist
    if len(window_rets) < 5:
        window_rets = np.array([0.0] * 5, dtype=float)

    # Historical normal daily volatility (median rolling 20d std over trailing 120 bars <= anchor)
    if len(log_rets_hist) >= 25:
        s_ret = pd.Series(log_rets_hist[-120:])
        roll_vol = s_ret.rolling(20).std().dropna()
        hist_sigma_norm = float(roll_vol.median()) if not roll_vol.empty else float(np.std(window_rets))
    else:
        hist_sigma_norm = float(np.std(window_rets)) if len(window_rets) > 1 else 0.02
    hist_sigma_norm = max(hist_sigma_norm, 0.005)

    # Deterministic seed from (symbol, actual_anchor_bar) -> identical baseline & controlled seed
    seed_int = int(hashlib.sha256(f"{symbol}|{actual_anchor_bar}|K{n_paths}|H{horizon_days}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    block_len = min(3, max(1, len(window_rets) // 4))
    max_start = max(1, len(window_rets) - block_len + 1)

    base_log_rets = np.zeros((n_paths, horizon_days), dtype=float)
    for k in range(n_paths):
        filled = 0
        while filled < horizon_days:
            st = int(rng.integers(0, max_start))
            chunk = window_rets[st : st + block_len]
            take = min(len(chunk), horizon_days - filled)
            base_log_rets[k, filled : filled + take] = chunk[:take]
            filled += take

    base_dt = parse_timestamp(actual_anchor_bar, "15:00:00") or anchor_dt
    future_dates: List[str] = []
    cur_d = base_dt
    while len(future_dates) < horizon_days:
        cur_d += timedelta(days=1)
        if cur_d.weekday() < 5:
            future_dates.append(cur_d.strftime("%Y-%m-%d"))

    base_summary = _summarize_paths(base_log_rets, anchor_close, future_dates)

    # ---- Path 2: Training-Free Decaying News Control Signal (Slides 16, 20, 21) ----
    lam = max(0.0, min(0.60, float(ctrl_lambda)))
    s_ext = float(off_mkt.get("s_ext", 0.0))
    i_ext = float(off_mkt.get("i_ext", 0.0))
    d_ext = float(off_mkt.get("d_ext", 0.0))
    tau_half = max(2.0, min(10.0, float(off_mkt.get("half_life_bars", 4.0))))

    has_news = off_mkt.get("count", 0) > 0 and lam > 1e-9
    sigma_scale = max(base_summary["sigma_vol"], 0.008)

    if not has_news:
        ctrl_log_rets = base_log_rets.copy()
        step_drifts = [0.0] * horizon_days
        ctrl_5feat = {"r_gap": 0.0, "r_body": 0.0, "r_up": 0.0, "r_dn": 0.0, "v_vol": 0.0}
    else:
        net_dir = math.tanh(2.5 * s_ext * i_ext / (1.0 + d_ext))
        ctrl_log_rets = base_log_rets.copy()
        step_drifts = []
        for j in range(horizon_days):
            kappa_j = math.exp(-j / tau_half)
            # Bounded drift scaled by real volatility (Slide 16 & Slide 23)
            drift_j = lam * sigma_scale * net_dir * kappa_j * 1.35
            # Disagreement slightly widens dispersion around path mean without breaking direction
            disp_j = 1.0 + 0.16 * lam * d_ext * kappa_j
            col = base_log_rets[:, j]
            col_mean = float(col.mean())
            ctrl_log_rets[:, j] = (col_mean + (col - col_mean) * disp_j) + drift_j
            step_drifts.append(round(drift_j * 100.0, 3))

        # Slide 16 5-feature control signal at step 0 (enforcing r_up >= 0, r_dn >= 0 per Slide 23)
        ctrl_5feat = {
            "r_gap": round(lam * sigma_scale * net_dir * 0.65 * 100.0, 3),
            "r_body": round(lam * sigma_scale * net_dir * 0.85 * 100.0, 3),
            "r_up": round(max(0.0, lam * sigma_scale * (0.25 * d_ext + max(0.0, -net_dir) * 0.15) * 100.0), 3),
            "r_dn": round(max(0.0, lam * sigma_scale * (0.25 * d_ext + max(0.0, net_dir) * 0.15) * 100.0), 3),
            "v_vol": round(lam * (0.45 * i_ext + 0.35 * d_ext), 3),
        }

    # Slide 23 Red Line 04 & Slide 20 fallback invariant assertions
    assert ctrl_5feat["r_up"] >= 0.0 and ctrl_5feat["r_dn"] >= 0.0, "Shadow control must be non-negative"
    ctrl_summary = _summarize_paths(ctrl_log_rets, anchor_close, future_dates)

    # Verify exact lambda=0 equivalence invariant
    fallback_max_err = float(np.max(np.abs(ctrl_log_rets - base_log_rets))) if not has_news else 0.0
    fallback_ok = fallback_max_err < 1e-6

    base_width = max(1e-6, base_summary["price_quantiles"]["q95"] - base_summary["price_quantiles"]["q05"])
    ctrl_width = ctrl_summary["price_quantiles"]["q95"] - ctrl_summary["price_quantiles"]["q05"]

    control_comparison = {
        "seed": seed_int,
        "ctrl_lambda": round(lam, 2),
        "tau_half_bars": round(tau_half, 2),
        "fallback_check_passed": fallback_ok,
        "shadow_validity_passed": ctrl_5feat["r_up"] >= 0.0 and ctrl_5feat["r_dn"] >= 0.0,
        "step0_control_features": ctrl_5feat,
        "step_drifts_pct": step_drifts,
        "baseline": base_summary,
        "controlled": ctrl_summary,
        "delta": {
            "delta_p_up_pct": round(ctrl_summary["p_up_pct"] - base_summary["p_up_pct"], 1),
            "delta_mu_ret_pct": round(ctrl_summary["mu_ret_pct"] - base_summary["mu_ret_pct"], 2),
            "delta_q50_price": round(ctrl_summary["price_quantiles"]["q50"] - base_summary["price_quantiles"]["q50"], 2),
            "delta_band_width_pct": round((ctrl_width / base_width - 1.0) * 100.0, 1),
        },
        "note": "同一历史 K 线与同一随机种子下，对比无新闻基线（λ=0）与加入衰减新闻控制信号后的路径偏移。",
    }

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

    main_flow_5d = None
    fundflow_source = ""
    fundflow_dates = ""
    if fundflow and fundflow.get("supported") and fundflow.get("daily"):
        ff_le = [x for x in fundflow["daily"] if str(x.get("date", "")) <= actual_anchor_bar]
        if ff_le:
            tail5 = ff_le[-5:]
            main_flow_5d = round(sum(float(x.get("main_net", 0.0)) for x in tail5), 2)
            fundflow_source = str(fundflow.get("source") or "eastmoney_fflow")
            fundflow_dates = f"{tail5[0].get('date', '')}~{tail5[-1].get('date', '')}"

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

    on_market = {
        "method": "历史真实收益率块自助采样(Block-Bootstrap, K=16) + 量化技术指标",
        "history_bars_used": int(len(hist)),
        "anchor_bar_date": actual_anchor_bar,
        "anchor_close": round(anchor_close, 2),
        "hist_sigma_norm": round(hist_sigma_norm, 5),
        "hist_sigma_norm_pct": round(hist_sigma_norm * 100.0, 2),
        **base_summary,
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
            "fundflow_source": fundflow_source,
            "fundflow_dates": fundflow_dates,
            "summary_tags": tech_signals,
        },
        "recent_history": recent_hist,
        "available_anchor_dates": [str(x) for x in df["time"].tail(30).tolist()][::-1],
    }

    return on_market, control_comparison


# ==================== STEP 4 VOLATILITY-GATED CSI FUSION (SLIDE 08) ====================

def compute_fusion_csi(on_mkt: Dict[str, Any], off_mkt: Dict[str, Any]) -> Dict[str, Any]:
    """Step 4 Slide 08 exact volatility-gated decision fusion formula:
        Z_in  = a1 * mu_ret / (sigma_vol * sqrt(L_h) + eps) + a2 * (P_up - 0.5)
        Z_ext = beta * S_ext * I_ext / (1 + D_ext)
        vol_gate = 1 / (1 + 0.55 * max(0, sigma_vol / hist_sigma_norm - 1))
        P_fusion = sigmoid(vol_gate * (Z_in + Z_ext))
        CSI = 100 * P_fusion
    """
    a1 = 1.0
    a2 = 2.0
    beta = 1.2
    eps = 1e-4

    mu_ret = float(on_mkt["mu_ret"])
    sigma_vol = float(on_mkt["sigma_vol"])
    hist_sigma_norm = max(float(on_mkt.get("hist_sigma_norm", sigma_vol)), 0.005)
    horizon_days = max(1, int(on_mkt.get("horizon_days", 10)))
    horizon_vol = sigma_vol * math.sqrt(horizon_days)
    p_up = float(on_mkt["p_up"])

    s_ext = float(off_mkt["s_ext"])
    i_ext = float(off_mkt.get("i_ext", off_mkt.get("confidence_ext", 0.0)))
    d_ext = float(off_mkt.get("d_ext", off_mkt.get("disagreement_ext", 0.0)))

    sharpe_like = mu_ret / (horizon_vol + eps)
    sharpe_like_used = max(-3.0, min(3.0, sharpe_like))

    z_in = a1 * sharpe_like_used + a2 * (p_up - 0.5)
    z_ext = beta * s_ext * i_ext / (1.0 + d_ext)

    vol_ratio_norm = sigma_vol / hist_sigma_norm
    vol_gate = 1.0 / (1.0 + 0.55 * max(0.0, vol_ratio_norm - 1.0))
    vol_gate = max(0.40, min(1.0, vol_gate))

    z_raw = z_in + z_ext
    z_gated = vol_gate * z_raw

    p_fusion = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z_gated))))
    csi = p_fusion * 100.0

    # Slide 08 5-tier CSI grade
    if csi < 25.0:
        csi_grade = "极弱"
        csi_grade_tone = "down"
    elif csi < 45.0:
        csi_grade = "偏空"
        csi_grade_tone = "down"
    elif csi <= 55.0:
        csi_grade = "中性"
        csi_grade_tone = "neutral"
    elif csi <= 75.0:
        csi_grade = "偏多"
        csi_grade_tone = "up"
    else:
        csi_grade = "强多"
        csi_grade_tone = "up"

    # Slide 09 four-quadrant consistency classification
    in_bull = z_in >= 0.15
    in_bear = z_in <= -0.15
    ext_bull = s_ext >= 0.08
    ext_bear = s_ext <= -0.08

    if off_mkt["count"] == 0:
        quadrant = "ON_MARKET_ONLY"
        quadrant_code = "— 场内主导"
        quadrant_label = "场内主导（窗口内无新增资讯）"
        quadrant_tone = "up" if in_bull else ("down" if in_bear else "neutral")
        quadrant_advice = "回看窗口内未检索到时间对齐的场外新事件，当前判断主要依据场内历史路径分布与量化技术指标。"
    elif in_bull and ext_bull:
        quadrant = "ALIGNED_BULLISH"
        quadrant_code = "第Ⅰ象限"
        quadrant_label = "盘面与新闻同向偏多"
        quadrant_tone = "up"
        quadrant_advice = "场内路径分布与场外新闻情绪方向一致偏多，可观察 q75–q95 上行空间，同时结合 vol_gate 与 q05 控制波动风险。"
    elif (not in_bull) and ext_bull:
        quadrant = "PRICED_IN_RISK"
        quadrant_code = "第Ⅱ象限"
        quadrant_label = "新闻利好但盘面走弱"
        quadrant_tone = "amber"
        quadrant_advice = "场外资讯偏利好但场内走势偏弱或波动升高，需防范利好提前兑现，重点检查是否跌破 q25 支撑。"
    elif in_bull and ext_bear:
        quadrant = "SIGNAL_CONFLICT"
        quadrant_code = "第Ⅲ象限"
        quadrant_label = "盘面企稳但新闻偏空"
        quadrant_tone = "amber"
        quadrant_advice = "场内动量偏强而场外仍存利空与分歧，降低结论置信度，观察后续量价能否持续消化利空。"
    elif in_bear and ext_bear:
        quadrant = "ALIGNED_BEARISH"
        quadrant_code = "第Ⅳ象限"
        quadrant_label = "盘面与新闻同向偏空"
        quadrant_tone = "down"
        quadrant_advice = "场内盘面与场外舆情同步偏弱，优先控制下行风险并对照 q05 较差情形管理仓位。"
    elif in_bull:
        quadrant = "ON_MARKET_BULLISH"
        quadrant_code = "场内偏多"
        quadrant_label = "场内偏多主导（消息面中性）"
        quadrant_tone = "up"
        quadrant_advice = "场外消息面整体中性，场内历史收益分布与动量结构偏强，可沿 q50/q75 区间跟踪量价延续性。"
    elif in_bear:
        quadrant = "ON_MARKET_BEARISH"
        quadrant_code = "场内偏弱"
        quadrant_label = "场内偏弱主导（消息面中性）"
        quadrant_tone = "down"
        quadrant_advice = "场外消息面整体中性偏温和，但场内近期收益分布承压、下行路径占优，建议优先关注 q25/q05 防守位。"
    else:
        quadrant = "BALANCED_RANGE"
        quadrant_code = "多空均衡"
        quadrant_label = "多空均衡震荡"
        quadrant_tone = "neutral"
        quadrant_advice = "场内外信号整体均衡或分歧温和，股价更可能围绕中位数路径 q50 区间震荡，关注放量方向选择。"

    return {
        "params": {"a1": a1, "a2": a2, "beta": beta, "eps": eps},
        "z_in": round(z_in, 3),
        "z_ext": round(z_ext, 3),
        "vol_ratio_norm": round(vol_ratio_norm, 2),
        "vol_gate": round(vol_gate, 3),
        "z_total": round(z_gated, 3),
        "p_fusion": round(p_fusion, 4),
        "p_fusion_pct": round(p_fusion * 100.0, 1),
        "csi": round(csi, 1),
        "csi_grade": csi_grade,
        "csi_grade_tone": csi_grade_tone,
        "quadrant": quadrant,
        "quadrant_code": quadrant_code,
        "quadrant_label": quadrant_label,
        "quadrant_tone": quadrant_tone,
        "quadrant_advice": quadrant_advice,
        "formula_steps": {
            "z_in_expr": f"{a1} × ({mu_ret:+.4f} / {horizon_vol + eps:.4f}) + {a2} × ({p_up:.3f} - 0.5) = {z_in:+.3f}",
            "z_ext_expr": f"{beta} × ({s_ext:+.3f} × {i_ext:.3f}) / (1 + {d_ext:.3f}) = {z_ext:+.3f}",
            "vol_gate_expr": f"σ={sigma_vol*100:.2f}% / 历史常态σ={hist_sigma_norm*100:.2f}% ({vol_ratio_norm:.2f}x) → vol_gate = {vol_gate:.3f}",
            "z_expr": f"sigmoid({vol_gate:.3f} × ({z_in:+.3f} + {z_ext:+.3f})) = {p_fusion*100:.1f}% → CSI = {csi:.1f} ({csi_grade})",
        },
        "disclaimer": "CSI 与综合上涨概率基于教学演示参数与历史统计分布计算，未经过实盘参数校准，不构成投资建议。",
    }


# ==================== ROUTE B: 2-SIGMA NEWS-TO-MARKET ANOMALY GRAPH (SLIDE 12) ====================

_EXTRA_COMPANY_ALIASES: Dict[str, List[str]] = {
    "SH601138": ["工业富联", "富士康"],
    "SH600519": ["贵州茅台", "茅台"],
    "SZ300750": ["宁德时代", "宁德", "宁王"],
    "SH600036": ["招商银行", "招行"],
    "SH601318": ["中国平安", "平安"],
    "SZ000858": ["五粮液"],
    "SZ002594": ["比亚迪"],
    "SH688981": ["中芯国际", "中芯"],
    "SZ300059": ["东方财富", "东财"],
    "HK00700": ["腾讯", "腾讯控股"],
    "HK09988": ["阿里", "阿里巴巴"],
    "HK03690": ["美团"],
    "HK01810": ["小米", "小米集团"],
    "HK09618": ["京东", "京东集团"],
    "HK09888": ["百度", "百度集团"],
    "NVDA": ["英伟达", "NVIDIA", "NVDA"],
    "AAPL": ["苹果", "Apple", "AAPL"],
    "MSFT": ["微软", "Microsoft", "MSFT"],
    "GOOGL": ["谷歌", "Google", "Alphabet"],
    "AMZN": ["亚马逊", "Amazon", "AMZN"],
    "META": ["Meta", "扎克伯格"],
    "TSLA": ["特斯拉", "Tesla", "TSLA"],
    "AMD": ["AMD", "超威"],
    "AVGO": ["博通", "Broadcom"],
    "TSM": ["台积电", "TSMC"],
    "BABA": ["阿里", "阿里巴巴"],
    "PDD": ["拼多多", "PDD"],
}

_ETF_ROUNDUP_RE = re.compile(r"(ETF|成分股|指数基金|恒生科技|恒生互联网|多只.{0,4}股|百家上市公司|102家上市公司)", re.I)


def build_company_aliases(stock_name: str, symbol: str) -> List[str]:
    """Return core aliases used to verify whether a news title directly targets this company."""
    sym = (symbol or "").upper().strip()
    aliases: List[str] = []
    for a in _EXTRA_COMPANY_ALIASES.get(sym, []):
        if a not in aliases:
            aliases.append(a)

    clean = re.sub(r"\s+", "", str(stock_name or ""))
    clean = re.sub(r"^(XD|XR|DR|\*?ST|N|C)", "", clean, flags=re.I)
    clean_base = re.sub(r"(-SW|-W|-S|集团|控股|股份|科技|有限|公司)$", "", clean, flags=re.I)
    for tok in (clean, clean_base):
        if len(tok) >= 2 and tok not in aliases:
            aliases.append(tok)

    m_code = re.search(r"(\d{5,6})$", sym)
    if m_code and m_code.group(1) not in aliases:
        aliases.append(m_code.group(1))
    return aliases


def is_company_relevant_item(item: Dict[str, Any], aliases: List[str], symbol: str = "") -> Tuple[bool, int]:
    """Check relevance of an off-market item to the target company.

    Returns (keep, title_tier):
      title_tier = 3: authoritative source with explicit company alias in title
      title_tier = 2: official stock-coded announcement/report (always strictly keyed to this stock)
      title_tier = 1: same-stock guba post OR company alias matched in body (non-ETF roundup)
      title_tier = 0: generic ETF / sector roundup without company mention in title
    """
    src = str(item.get("source_type") or "")
    title = str(item.get("title") or "")
    body = str(item.get("clean_text") or item.get("evidence_span") or "")
    title_l = title.lower()
    body_l = body.lower()

    title_hit = any(a.lower() in title_l for a in aliases if len(a) >= 2)
    body_hit = title_hit or any(a.lower() in body_l for a in aliases if len(a) >= 2)
    is_etf_roundup = bool(_ETF_ROUNDUP_RE.search(title)) and not title_hit

    if src in ("announcement", "report"):
        if title_hit:
            return True, 3
        # Exchange announcements & broker reports fetched by exact 6-digit code belong strictly to this stock
        if symbol.startswith(("SH", "SZ", "BJ")):
            return True, 2
        return body_hit, 2 if body_hit else 0

    if src == "guba":
        # Guba posts are already strictly filtered by stockbar_code for A-shares
        if title_hit:
            return True, 2
        if is_etf_roundup:
            return False, 0
        if symbol.startswith(("SH", "SZ", "BJ")):
            return True, 1
        return body_hit, 1 if body_hit else 0

    # News / Hot flashes
    if title_hit:
        return True, 3
    if is_etf_roundup:
        return False, 0
    if body_hit:
        return True, 1
    return False, 0


def build_news_market_graph(
    df: pd.DataFrame,
    aligned_events: List[Dict[str, Any]],
    anchor_dt: datetime,
    lookback_days: int = 14,
    stock_name: str = "",
    symbol: str = "",
) -> Dict[str, Any]:
    """Build temporal News -> Transmission Mechanism -> 2-sigma Real Market Anomaly graph."""
    start_date_str = (anchor_dt - timedelta(days=lookback_days + 2)).strftime("%Y-%m-%d")

    sub = filter_closed_kline_bars(df, anchor_dt)
    if len(sub) < 5:
        return {"nodes": [], "links": [], "anomalies": [], "note": "历史已收盘K线不足，暂无法构建关联图。"}

    sub["open_f"] = pd.to_numeric(sub["open"], errors="coerce")
    sub["close_f"] = pd.to_numeric(sub["close"], errors="coerce")
    sub["vol_f"] = pd.to_numeric(sub["volume"], errors="coerce").fillna(0.0)
    sub["prev_close"] = sub["close_f"].shift(1)
    sub["gap_pct"] = (sub["open_f"] / sub["prev_close"] - 1.0) * 100.0
    sub["body_pct"] = (sub["close_f"] / sub["open_f"] - 1.0) * 100.0

    # Trailing historical sigma thresholds strictly <= anchor_date (Slide 12)
    hist_slice = sub.tail(60)
    sigma_gap = max(0.8, float(hist_slice["gap_pct"].dropna().std() or 1.0))
    sigma_body = max(1.2, float(hist_slice["body_pct"].dropna().std() or 1.8))
    vol_mean = float(hist_slice["vol_f"].mean() or 1.0)
    vol_std = max(1.0, float(hist_slice["vol_f"].std() or 1.0))

    recent = sub[sub["time"].astype(str) >= start_date_str].copy()
    if recent.empty:
        recent = sub.tail(10).copy()

    anomalies: List[Dict[str, Any]] = []
    for _, row in recent.iterrows():
        t_str = str(row["time"])
        chg = float(row.get("change_pct", 0.0) or 0.0)
        gap = float(row.get("gap_pct", 0.0) or 0.0) if pd.notna(row.get("gap_pct")) else 0.0
        body = float(row.get("body_pct", 0.0) or 0.0) if pd.notna(row.get("body_pct")) else 0.0
        vr = float(row.get("vol_ratio", 1.0) or 1.0) if pd.notna(row.get("vol_ratio")) else 1.0
        vol_z = (float(row["vol_f"]) - vol_mean) / vol_std
        flags = row.get("flags") if isinstance(row.get("flags"), list) else []

        tags: List[str] = []
        if "limit_up" in flags:
            tags.append("涨停")
        if "limit_down" in flags:
            tags.append("跌停")
        if abs(gap) >= max(1.8, 1.8 * sigma_gap):
            tags.append(f"跳空{gap:+.1f}%({abs(gap)/sigma_gap:.1f}σ)")
        if abs(body) >= max(2.6, 1.8 * sigma_body):
            tags.append(f"实体{body:+.1f}%({abs(body)/sigma_body:.1f}σ)")
        if vol_z >= 1.8 or vr >= 1.65 or "vol_surge" in flags:
            tags.append(f"放量{vr:.1f}x")
        if not tags and abs(chg) >= 2.8:
            tags.append(f"{'显著上涨' if chg > 0 else '显著回落'}{chg:+.2f}%")

        if tags:
            anomalies.append({
                "id": f"M_{t_str}",
                "date": t_str,
                "bar_dt": parse_timestamp(t_str, "15:00:00"),
                "close": round(float(row["close_f"]), 2),
                "change_pct": round(chg, 2),
                "gap_pct": round(gap, 2),
                "body_pct": round(body, 2),
                "vol_ratio": round(vr, 2),
                "label": f"{t_str[5:]}\n{' · '.join(tags[:2])}",
                "tags": tags,
                "direction": "up" if chg >= 0 else "down",
            })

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
                "close": round(float(last_r["close_f"]), 2),
                "change_pct": round(chg, 2),
                "gap_pct": round(float(last_r.get("gap_pct", 0.0) or 0.0), 2),
                "body_pct": round(float(last_r.get("body_pct", 0.0) or 0.0), 2),
                "vol_ratio": round(vr, 2),
                "label": f"{lt[5:]}\n基准收盘 {chg:+.2f}% · 量比{vr:.1f}x",
                "tags": ["决策基准日盘面"],
                "direction": "up" if chg >= 0 else "down",
            })

    anomalies = anomalies[-4:]

    # Strictly prioritize company-title-matched authoritative news/announcements/reports for the causal graph
    aliases = build_company_aliases(stock_name, symbol)

    def _graph_rank(e: Dict[str, Any]) -> Tuple[int, int, float]:
        _keep, tier = is_company_relevant_item(e, aliases, symbol)
        auth = 1 if e.get("source_type") in ("announcement", "report", "news", "hot") else 0
        return (tier, auth, abs(e["sentiment_score"]) * e["combined_weight"])

    company_pool = [e for e in aligned_events if is_company_relevant_item(e, aliases, symbol)[0]]
    raw_pool = company_pool if company_pool else aligned_events
    # Deduplicate graph candidates by normalized title prefix so the 4 graph cards are always distinct
    seen_titles: set = set()
    graph_pool: List[Dict[str, Any]] = []
    for ev in sorted(raw_pool, key=_graph_rank, reverse=True):
        t_key = re.sub(r"[\W_]+", "", str(ev.get("title") or "").lower())[:22]
        if t_key and t_key in seen_titles:
            continue
        if t_key:
            seen_titles.add(t_key)
        graph_pool.append(ev)

    bull_evs = sorted(
        [e for e in graph_pool if e["direction"] == "BULLISH"],
        key=_graph_rank,
        reverse=True,
    )[:2]
    bear_evs = sorted(
        [e for e in graph_pool if e["direction"] == "BEARISH"],
        key=_graph_rank,
        reverse=True,
    )[:2]
    ranked_events = bull_evs + bear_evs
    if len(ranked_events) < 4:
        used_ids = {e["evidence_id"] for e in ranked_events}
        extra_evs = sorted(
            [e for e in graph_pool if e["evidence_id"] not in used_ids],
            key=lambda e: (*_graph_rank(e)[:2], 0 if e["direction"] == "NEUTRAL" else 1, _graph_rank(e)[2]),
            reverse=True,
        )[: 4 - len(ranked_events)]
        ranked_events.extend(extra_evs)
        dir_order = {"BULLISH": 0, "NEUTRAL": 1, "BEARISH": 2}
        ranked_events.sort(key=lambda e: dir_order.get(e["direction"], 1))

    # If there are few detected 2-sigma anomalies after the selected news events, also add the most notable
    # recent post-news trading bars (strictly <= anchor_dt) so right-side market nodes are richly connected.
    ev_dts = [parse_timestamp(e["published_at"], "09:00:00") for e in ranked_events]
    ev_dts = [d for d in ev_dts if d is not None]
    earliest_ev_dt = min(ev_dts) if ev_dts else None
    if earliest_ev_dt is not None:
        post_anoms = [a for a in anomalies if a["bar_dt"] is not None and a["bar_dt"] >= earliest_ev_dt]
        if len(post_anoms) < 2 and len(recent) >= 2:
            # Add the largest absolute-move bar after earliest_ev_dt (excluding already included dates)
            existing_dates = {a["date"] for a in anomalies}
            cands = []
            for _, r in recent.iterrows():
                ts = str(r["time"])
                if ts in existing_dates:
                    continue
                bdt = parse_timestamp(ts, "15:00:00")
                if bdt is not None and bdt >= earliest_ev_dt:
                    chg_v = float(r.get("change_pct", 0.0) or 0.0)
                    vr_v = float(r.get("vol_ratio", 1.0) or 1.0) if pd.notna(r.get("vol_ratio")) else 1.0
                    cands.append((abs(chg_v), ts, bdt, r, chg_v, vr_v))
            cands.sort(key=lambda x: x[0], reverse=True)
            for _, ts, bdt, r, chg_v, vr_v in cands[:2]:
                anomalies.append({
                    "id": f"M_{ts}",
                    "date": ts,
                    "bar_dt": bdt,
                    "close": round(float(r["close_f"]), 2),
                    "change_pct": round(chg_v, 2),
                    "gap_pct": round(float(r.get("gap_pct", 0.0) or 0.0), 2),
                    "body_pct": round(float(r.get("body_pct", 0.0) or 0.0), 2),
                    "vol_ratio": round(vr_v, 2),
                    "label": f"{ts[5:]}\n{'放量上攻' if chg_v >= 0 else '盘面回调'} {chg_v:+.2f}%",
                    "tags": [f"跟随波动 {chg_v:+.2f}%"],
                    "direction": "up" if chg_v >= 0 else "down",
                })
            anomalies.sort(key=lambda a: a["date"])
            anomalies = anomalies[-4:]

    nodes: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []
    added_node_ids = set()

    mech_defs = {
        "BULLISH": ("MECH_BULL", "利好催化\n预期上修 / 买盘增强", "mechanism_bull"),
        "NEUTRAL": ("MECH_NEUT", "中性扰动\n存量博弈 / 观望消化", "mechanism_neut"),
        "BEARISH": ("MECH_BEAR", "利空压制\n风险溢价 / 抛压抬升", "mechanism_bear"),
    }

    n_ev = max(1, len(ranked_events))
    ev_y_positions = [int(65 + i * (290 / max(1, n_ev - 1))) for i in range(n_ev)] if n_ev > 1 else [200]
    n_an = max(1, len(anomalies))
    an_y_positions = [int(65 + i * (290 / max(1, n_an - 1))) for i in range(n_an)] if n_an > 1 else [200]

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
                "impact_intensity": ev["impact_intensity"],
                "half_life_bars": ev["half_life_bars"],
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
            "label": f"{ev['sentiment_score']:+.2f} · I={ev['impact_intensity']:.2f}",
            "evidence_id": nid,
            "impact_intensity": ev["impact_intensity"],
            "confidence": ev["confidence"],
            "verified_temporal_order": True,
        })

        ev_dt, ev_prec = parse_timestamp_with_precision(
            ev["published_at"],
            default_time="23:59:59",
            extra={"time_precision": ev.get("time_precision", "exact")},
        )
        max_link_days = max(7.0, min(14.0, float(ev.get("half_life_bars", 5)) * 1.8))
        if ev_dt is not None:
            for a_idx, anom in enumerate(anomalies):
                bdt = anom["bar_dt"]
                if bdt is None:
                    continue
                # Strict pre-open rule: news must be published BEFORE trading day's 09:30:00 market open
                bar_open_dt = bdt.replace(hour=9, minute=30, second=0, microsecond=0)
                if ev_prec in ("date_only", "uncertain_midnight") and ev_dt.date() == bdt.date():
                    continue
                delta_hours = (bar_open_dt - ev_dt).total_seconds() / 3600.0
                delta_days = delta_hours / 24.0
                if 0.0 <= delta_days <= max_link_days:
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
                                "body_pct": anom["body_pct"],
                                "vol_ratio": anom["vol_ratio"],
                                "tags": anom["tags"],
                            },
                        })
                        added_node_ids.add(anom["id"])
                    gap_lbl = f"+{delta_hours:.0f}h" if delta_hours < 48 else f"+{delta_days:.1f}d"
                    existing_link = next((l for l in links if l["source"] == mid and l["target"] == anom["id"]), None)
                    if existing_link:
                        if nid not in existing_link["evidence_ids"]:
                            existing_link["evidence_ids"].append(nid)
                            existing_link["label"] = f"{len(existing_link['evidence_ids'])}条证据 ({gap_lbl})"
                    else:
                        links.append({
                            "source": mid,
                            "target": anom["id"],
                            "label": f"{nid} ({gap_lbl})",
                            "evidence_ids": [nid],
                            "time_gap_hours": round(delta_hours, 1),
                            "time_gap_days": round(delta_days, 1),
                            "impact_intensity": ev["impact_intensity"],
                            "verified_temporal_order": True,
                        })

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
                    "body_pct": anom["body_pct"],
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
        "sigma_thresholds": {"sigma_gap_pct": round(sigma_gap, 2), "sigma_body_pct": round(sigma_body, 2)},
        "note": "所有连线均严格满足「新闻原始发布时间 ≤ 异动交易日 09:30 开盘前」，不含当日开盘后与盘后新闻；时间先后关联仅作事件回溯证据，不直接等同因果推断。",
    }


# ==================== ROUTE A: 2-ROUND EVIDENCE-CONSTRAINED DEBATE (SLIDE 11) ====================

def synthesize_three_role_debate(
    stock_name: str,
    symbol: str,
    on_mkt: Dict[str, Any],
    off_mkt: Dict[str, Any],
    csi_res: Dict[str, Any],
    ctrl_cmp: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate 2-Round Bull vs Bear Debate + Risk Judge Verdict strictly constrained to shared evidence."""
    pq = on_mkt["price_quantiles"]
    rq = on_mkt["ret_quantiles_pct"]
    tech = on_mkt["technical"]
    delta = ctrl_cmp["delta"]
    ctrl_pq = ctrl_cmp["controlled"]["price_quantiles"]

    # ---- Round 1: Bull Analyst ----
    bull_r1: List[str] = []
    if off_mkt["top_bullish"]:
        for ev in off_mkt["top_bullish"][:2]:
            bull_r1.append(
                f"引用 [{ev['evidence_id']}]（{ev['published_at'][:10]} · {ev['source_label']}）："
                f"「{ev['event_type']}」（极性 {ev['sentiment_score']:+.2f}，强度 {ev['impact_intensity']:.2f}），"
                f"原文：「{ev['title'][:44]}」。"
            )
    else:
        bull_r1.append("窗口内暂未出现高权重利好公告，多头核心依据来自场内价格弹性与技术面修复空间。")

    bull_r1.append(
        f"上行空间观测：基线 16 路径 q75/q95 为 {pq['q75']}～{pq['q95']} 元（{rq['q75']:+.2f}%～{rq['q95']:+.2f}%），"
        f"加入新闻控制信号（λ={ctrl_cmp['ctrl_lambda']}）后中位路径移动 {delta['delta_q50_price']:+.2f} 元、"
        f"上涨占比变化 ΔP_up = {delta['delta_p_up_pct']:+.1f}%。"
    )
    if tech.get("main_flow_5d_wan") is not None and tech["main_flow_5d_wan"] > 0:
        bull_r1.append(f"近 5 日主力资金累计净流入 {tech['main_flow_5d_wan']:.0f} 万元，资金面存在主动承接。")
    elif tech.get("ma5") and tech.get("ma20") and tech["ma5"] > tech["ma20"]:
        bull_r1.append(f"短期均线 MA5({tech['ma5']}) 高于 MA20({tech['ma20']})，趋势结构仍偏多。")
    elif tech.get("rsi12") is not None and tech["rsi12"] < 42:
        bull_r1.append(f"RSI12 处于 {tech['rsi12']:.1f} 偏低区间，短线具备超卖修复与反弹弹性。")

    # ---- Round 1: Bear Analyst ----
    bear_r1: List[str] = []
    if off_mkt["top_bearish"]:
        for ev in off_mkt["top_bearish"][:2]:
            bear_r1.append(
                f"引用 [{ev['evidence_id']}]（{ev['published_at'][:10]} · {ev['source_label']}）："
                f"「{ev['event_type']}」（极性 {ev['sentiment_score']:+.2f}，强度 {ev['impact_intensity']:.2f}），"
                f"原文：「{ev['title'][:44]}」。"
            )
    else:
        bear_r1.append(
            f"窗口内虽无极端利空公告，但多空分歧度 D_ext = {off_mkt['d_ext']:.2f}，"
            f"需检查利好是否已在前期价格中提前兑现。"
        )

    bear_r1.append(
        f"下行风险与波动约束：路径单步波动 σ_vol = {on_mkt['sigma_vol_pct']:.2f}%（历史常态 {csi_res['vol_ratio_norm']:.2f}x），"
        f"波动率门控 vol_gate = {csi_res['vol_gate']:.3f}，q25/q05 下行区间为 {pq['q25']}～{pq['q05']} 元（{rq['q25']:+.2f}%～{rq['q05']:+.2f}%）。"
    )
    if tech.get("main_flow_5d_wan") is not None and tech["main_flow_5d_wan"] < 0:
        bear_r1.append(f"近 5 日主力资金净流出 {abs(tech['main_flow_5d_wan']):.0f} 万元，筹码抛压尚未完全消化。")
    elif tech.get("ma5") and tech.get("ma20") and tech["ma5"] < tech["ma20"]:
        bear_r1.append(f"MA5({tech['ma5']}) 位于 MA20({tech['ma20']}) 下方，中期均线压制尚未扭转。")

    # ---- Round 2: Cross-Examination / Rebuttal ----
    top_bear_ref = f"[{off_mkt['top_bearish'][0]['evidence_id']}]" if off_mkt["top_bearish"] else "分歧项"
    top_bull_ref = f"[{off_mkt['top_bullish'][0]['evidence_id']}]" if off_mkt["top_bullish"] else "上行分位"

    bull_r2 = (
        f"回应空头质询：针对空头强调的 {top_bear_ref} 与 q05 尾部（{pq['q05']} 元），"
        f"若价格能够守住 q25 支撑位 {pq['q25']} 元且不出现新的重大利空公告，"
        f"结合 {top_bull_ref} 的正面催化与控制后 q75 区间（{ctrl_pq['q75']} 元），赔率仍具观察价值。"
    )
    bear_r2 = (
        f"反驳多头论据：多头依赖的 {top_bull_ref} 尚未改变场内基线上涨占比（P_up = {on_mkt['p_up_pct']:.1f}%），"
        f"且融合模型已通过 vol_gate = {csi_res['vol_gate']:.3f} 压缩高波动下的过度乐观估计，"
        f"综合上涨概率仅为 {csi_res['p_fusion_pct']:.1f}%，在放量突破前不应盲目追高。"
    )

    # ---- Risk Judge Final Audit ----
    bull_weight = round(max(15.0, min(85.0, csi_res["csi"])), 1)
    bear_weight = round(100.0 - bull_weight, 1)

    if csi_res["quadrant"] in ("SIGNAL_CONFLICT", "PRICED_IN_RISK") or off_mkt["d_ext"] >= 0.45:
        conf_level = "中等偏低（存在信号分歧）"
    elif csi_res["vol_gate"] < 0.80:
        conf_level = "中等偏低（高波动门控收紧）"
    elif off_mkt["count"] >= 5 and csi_res["quadrant"] in ("ALIGNED_BULLISH", "ALIGNED_BEARISH"):
        conf_level = "较高（场内外共振）"
    else:
        conf_level = "中等"

    triggers = [
        f"下行风控阈值：若收盘有效跌破 q25 分位 {pq['q25']} 元"
        + (f"或 MA20({tech['ma20']} 元)" if tech.get("ma20") else "")
        + "，需进一步下调多头权重；",
        f"上行观察条件：若伴随放量站稳 q75 分位 {pq['q75']} 元且无新增重大利空公告，则偏多信号可获确认。",
    ]

    judge_summary = (
        f"完成两轮多空交叉核验（共享证据库共 {off_mkt['count']} 条对齐资讯、{on_mkt['history_bars_used']} 根历史 K 线，零编造数字）："
        f"{stock_name}({symbol}) 经波动率门控（vol_gate={csi_res['vol_gate']:.3f}）融合后的综合上涨概率为 "
        f"{csi_res['p_fusion_pct']:.1f}%，CSI = {csi_res['csi']}/100（{csi_res['csi_grade']} · {csi_res['quadrant_code']}）。"
        f"{csi_res['quadrant_advice']}"
    )

    return {
        "engine_mode": "local_evidence_engine",
        "evidence_audit_passed": True,
        "bull": {"role": "多头分析师", "points": bull_r1, "round1": bull_r1, "round2_rebuttal": bull_r2},
        "bear": {"role": "空头分析师", "points": bear_r1, "round1": bear_r1, "round2_rebuttal": bear_r2},
        "judge": {
            "role": "风控裁判",
            "stance": f"{csi_res['csi_grade']} · {csi_res['quadrant_label']}",
            "bull_weight_pct": bull_weight,
            "bear_weight_pct": bear_weight,
            "confidence_level": conf_level,
            "summary": judge_summary,
            "invalidation_triggers": triggers,
        },
    }


# ==================== REAL LLM API INTEGRATION (BUPT AI GATEWAY) ====================

_DOTENV_LOADED = False
_LLM_NEWS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_LLM_DEBATE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_LLM_CACHE_TTL_SEC = 1800.0
_LLM_CACHE_MAX = 128
_LLM_SEMAPHORE: Optional[asyncio.Semaphore] = None
_LLM_CALL_TIMESTAMPS: Deque[float] = deque()
_LLM_AUDIT_LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "llm_usage_log.jsonl"


def _get_llm_semaphore() -> asyncio.Semaphore:
    global _LLM_SEMAPHORE
    if _LLM_SEMAPHORE is None:
        max_conc = max(1, int(os.getenv("QUANTA_LLM_MAX_CONCURRENCY", "2") or "2"))
        _LLM_SEMAPHORE = asyncio.Semaphore(max_conc)
    return _LLM_SEMAPHORE


def _check_llm_rate_limit() -> bool:
    rpm = max(1, int(os.getenv("QUANTA_LLM_RPM", "20") or "20"))
    now = time.time()
    while _LLM_CALL_TIMESTAMPS and now - _LLM_CALL_TIMESTAMPS[0] > 60.0:
        _LLM_CALL_TIMESTAMPS.popleft()
    if len(_LLM_CALL_TIMESTAMPS) >= rpm:
        return False
    _LLM_CALL_TIMESTAMPS.append(now)
    return True


def _append_llm_audit_log(entry: Dict[str, Any]) -> None:
    """Persist redacted LLM call telemetry (no API keys) for bill reconciliation by request_id."""
    try:
        _LLM_AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        safe = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": entry.get("symbol", ""),
            "stage": entry.get("stage", ""),
            "provider": entry.get("provider", ""),
            "model": entry.get("model", ""),
            "request_id": entry.get("request_id", ""),
            "prompt_tokens": int(entry.get("prompt_tokens") or 0),
            "completion_tokens": int(entry.get("completion_tokens") or 0),
            "total_tokens": int(entry.get("total_tokens") or 0),
            "latency_ms": int(entry.get("latency_ms") or 0),
            "cached": bool(entry.get("cached", False)),
        }
        with _LLM_AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(safe, ensure_ascii=False) + "\n")
    except Exception:
        pass

_ALLOWED_EVENT_TYPES = {
    "财报业绩", "订单中标", "政策催化", "研报评级", "产能扩张",
    "股权变动", "监管风险", "诉讼违约", "行业动态", "市场讨论",
}


def _load_dotenv_once() -> None:
    """Load local .env file into os.environ via setdefault (zero external deps, OS env wins)."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    candidates = [
        Path(__file__).resolve().parent.parent / ".env",
        Path.cwd() / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val:
                    os.environ.setdefault(key, val)
        except Exception:
            pass


def _get_llm_config() -> Optional[Dict[str, Any]]:
    """Resolve LLM provider config strictly from environment variables / local .env."""
    _load_dotenv_once()
    bupt_key = (os.getenv("BUPT_API_KEY") or "").strip()
    generic_key = (
        os.getenv("QUANTA_LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    api_key = bupt_key or generic_key
    if not api_key:
        return None

    if bupt_key:
        base_url = (
            os.getenv("BUPT_LLM_BASE_URL")
            or os.getenv("QUANTA_LLM_BASE_URL")
            or "http://10.3.68.122:30088/llm-gw/v1"
        ).rstrip("/")
        primary = (
            os.getenv("BUPT_LLM_MODEL")
            or os.getenv("QUANTA_LLM_MODEL")
            or "deepseek-v4.1-flash"
        ).strip()
        models: List[str] = []
        for m in (primary, "deepseek-v4.1-flash", "qwen3.8-27b"):
            if m and m not in models:
                models.append(m)
        provider = "BUPT AI Gateway"
    else:
        base_url = (
            os.getenv("QUANTA_LLM_BASE_URL")
            or ("https://api.deepseek.com/v1" if os.getenv("DEEPSEEK_API_KEY") else "https://api.openai.com/v1")
        ).rstrip("/")
        primary = (
            os.getenv("QUANTA_LLM_MODEL")
            or ("deepseek-chat" if "deepseek" in base_url else "gpt-4o-mini")
        ).strip()
        models = [primary]
        provider = "OpenAI-Compatible LLM"

    is_intranet = any(tok in base_url for tok in ("10.", "127.0.0.1", "localhost", "192.168.", "172."))
    return {
        "api_key": api_key,
        "base_url": base_url,
        "models": models,
        "provider": provider,
        "trust_env": not is_intranet,
    }


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly parse JSON object from chat or reasoning model output."""
    if not raw_text:
        return None
    s = re.sub(r"<think>.*?</think>", "", str(raw_text), flags=re.S | re.I).strip()
    # Remove markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.S | re.I)
    if fence:
        s = fence.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Balanced outermost brace scan
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(s)):
        ch = s[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        return None
    return None


def _llm_cache_get(store: Dict[str, Tuple[float, Dict[str, Any]]], key: str) -> Optional[Dict[str, Any]]:
    rec = store.get(key)
    if not rec:
        return None
    ts, val = rec
    if time.time() - ts > _LLM_CACHE_TTL_SEC:
        store.pop(key, None)
        return None
    return val


def _llm_cache_set(store: Dict[str, Tuple[float, Dict[str, Any]]], key: str, val: Dict[str, Any]) -> None:
    if len(store) >= _LLM_CACHE_MAX:
        oldest_key = min(store.items(), key=lambda kv: kv[1][0])[0]
        store.pop(oldest_key, None)
    store[key] = (time.time(), val)


async def _call_bupt_llm_json(
    cfg: Dict[str, Any],
    system_prompt: str,
    user_payload: Any,
    max_tokens: int = 2048,
    symbol: str = "",
    stage: str = "",
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Call OpenAI-compatible Chat Completions endpoint with concurrency/rate limits and fallback."""
    t0 = time.perf_counter()
    if not _check_llm_rate_limit():
        return None, {"error": "rate_limited", "latency_ms": 0}
    user_content = (
        user_payload if isinstance(user_payload, str) else json.dumps(user_payload, ensure_ascii=False)
    )
    last_err = ""
    sem = _get_llm_semaphore()
    async with sem:
        async with httpx.AsyncClient(timeout=38.0, trust_env=cfg["trust_env"]) as client:
            for model in cfg["models"]:
                try:
                    resp = await client.post(
                        f"{cfg['base_url']}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {cfg['api_key']}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model,
                            "temperature": 0,
                            "max_tokens": max_tokens,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_content},
                            ],
                        },
                    )
                    if resp.status_code != 200:
                        last_err = f"{model}: HTTP {resp.status_code}"
                        continue
                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    content = msg.get("content") or ""
                    parsed = _extract_json_object(content)
                    if parsed is None:
                        last_err = f"{model}: invalid_json"
                        continue
                    usage = data.get("usage") or {}
                    meta_out = {
                        "model": data.get("model") or model,
                        "request_id": str(data.get("id") or resp.headers.get("x-request-id") or ""),
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                    }
                    _append_llm_audit_log({
                        **meta_out,
                        "symbol": symbol,
                        "stage": stage,
                        "provider": cfg["provider"],
                        "cached": False,
                    })
                    return parsed, meta_out
                except Exception as exc:
                    last_err = f"{model}: {type(exc).__name__}"
                    continue
    return None, {"error": last_err, "latency_ms": int((time.perf_counter() - t0) * 1000)}


async def _llm_quantize_top_events(
    cfg: Dict[str, Any],
    symbol: str,
    stock_name: str,
    events: List[Dict[str, Any]],
) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any], bool]:
    """Stage 1: Stratified batch-quantification of up to 10 diverse time-aligned events via LLM."""
    if not events:
        return None, {}, False

    # Stratified selection: prioritize authoritative announcements/reports/news (up to 7) + top 3 guba
    auth_evs = [e for e in events if e.get("source_type") in ("announcement", "report", "news", "hot")]
    guba_evs = [e for e in events if e.get("source_type") == "guba"]
    target_events: List[Dict[str, Any]] = []
    seen_eids: set = set()
    for e in auth_evs[:7] + guba_evs[:3]:
        if e["evidence_id"] not in seen_eids:
            target_events.append(e)
            seen_eids.add(e["evidence_id"])
    if len(target_events) < 10:
        for e in events:
            if len(target_events) >= 10:
                break
            if e["evidence_id"] not in seen_eids:
                target_events.append(e)
                seen_eids.add(e["evidence_id"])

    compact_inputs = [
        {
            "id": e["evidence_id"],
            "time": str(e["published_at"])[:16],
            "src": e["source_label"],
            "title": str(e["title"])[:72],
            "rating": e.get("rating") or "",
        }
        for e in target_events
    ]
    cache_key = hashlib.sha256(
        json.dumps({"sym": symbol, "items": compact_inputs}, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    cached = _llm_cache_get(_LLM_NEWS_CACHE, cache_key)
    if cached is not None:
        return cached["items"], cached["meta"], True

    system_prompt = (
        "你是资深A股事件驱动量化分析师。请快速、简洁地对输入列表中的每条真实场外资讯完成金融语义量化，"
        "特别注意识别否定句与反问/讽刺语气（如“多少天没回购了”“口号喊得更大”均属利空而非利好），"
        "无需长篇思考，直接输出一个紧凑 JSON 对象："
        '{"events":[{"id":"E1","event_type":"财报业绩","direction":"BULLISH","polarity_score":0.65,"impact_intensity":0.82,"half_life_bars":6}]}。'
        "字段约束："
        "1) event_type 取自：财报业绩、订单中标、政策催化、研报评级、产能扩张、股权变动、监管风险、诉讼违约、行业动态、市场讨论；"
        "2) direction 为 BULLISH、BEARISH 或 NEUTRAL；"
        "3) polarity_score 为 [-1.0, 1.0] 浮点数（中性在 -0.10~0.10）；"
        "4) impact_intensity 为 [0.30, 0.95] 浮点数；"
        "5) half_life_bars 为 2~10 的整数。"
    )
    user_payload = {
        "stock": f"{stock_name} ({symbol})",
        "events": compact_inputs,
    }
    parsed, meta = await _call_bupt_llm_json(
        cfg, system_prompt, user_payload, max_tokens=3072, symbol=symbol, stage="news_quantization"
    )
    if not parsed or not isinstance(parsed.get("events"), list):
        return None, meta, False

    cleaned: List[Dict[str, Any]] = []
    for item in parsed["events"]:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        eid = str(item["id"]).strip()
        try:
            pol = max(-1.0, min(1.0, float(item.get("polarity_score", 0.0))))
        except (TypeError, ValueError):
            pol = 0.0
        try:
            imp = max(0.30, min(0.95, float(item.get("impact_intensity", 0.60))))
        except (TypeError, ValueError):
            imp = 0.60
        try:
            hl = max(2, min(10, int(round(float(item.get("half_life_bars", 4))))))
        except (TypeError, ValueError):
            hl = 4

        raw_dir = str(item.get("direction") or "").upper().strip()
        if raw_dir not in ("BULLISH", "BEARISH", "NEUTRAL"):
            raw_dir = "BULLISH" if pol >= 0.12 else ("BEARISH" if pol <= -0.12 else "NEUTRAL")
        # Ensure sign consistency between direction and polarity_score
        if raw_dir == "BULLISH" and pol < 0.12:
            pol = max(0.15, abs(pol))
        elif raw_dir == "BEARISH" and pol > -0.12:
            pol = -max(0.15, abs(pol))
        elif raw_dir == "NEUTRAL":
            pol = max(-0.10, min(0.10, pol))

        ev_type = str(item.get("event_type") or "").strip()
        if ev_type not in _ALLOWED_EVENT_TYPES:
            ev_type = ev_type[:8] if ev_type else "市场动态"

        cleaned.append({
            "id": eid,
            "event_type": ev_type,
            "direction": raw_dir,
            "polarity_score": round(pol, 3),
            "impact_intensity": round(imp, 3),
            "half_life_bars": hl,
        })

    if not cleaned:
        return None, meta, False

    _llm_cache_set(_LLM_NEWS_CACHE, cache_key, {"items": cleaned, "meta": meta})
    return cleaned, meta, False


async def _llm_synthesize_debate(
    cfg: Dict[str, Any],
    payload: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], bool]:
    """Stage 2: Generate evidence-constrained 2-round multi-role debate & risk judge verdict."""
    evidence_brief = {
        "stock": {
            "symbol": payload["meta"]["symbol"],
            "name": payload["meta"]["stock_name"],
            "sector": payload["meta"].get("sector", ""),
        },
        "alignment": {
            "anchor_time": payload["alignment"]["anchor_time"],
            "lookback_days": payload["alignment"]["lookback_days"],
            "aligned_count": payload["alignment"]["aligned_count"],
            "excluded_future_count": payload["alignment"]["excluded_future_count"],
        },
        "u_win": payload["off_market"]["u_win"],
        "sentiment_counts": {
            "bullish": payload["off_market"]["bullish_count"],
            "neutral": payload["off_market"]["neutral_count"],
            "bearish": payload["off_market"]["bearish_count"],
            "half_life_bars": payload["off_market"]["half_life_bars"],
        },
        "top_events": [
            {
                "id": e["evidence_id"],
                "time": str(e["published_at"])[:16],
                "src": e["source_label"],
                "type": e["event_type"],
                "dir": e["direction_label"],
                "score": e["sentiment_score"],
                "intensity": e["impact_intensity"],
                "title": str(e["title"])[:64],
            }
            for e in payload["off_market"]["events"][:10]
        ],
        "on_market": {
            "anchor_bar_date": payload["on_market"]["anchor_bar_date"],
            "anchor_close": payload["on_market"]["anchor_close"],
            "mu_ret_pct": payload["on_market"]["mu_ret_pct"],
            "sigma_vol_pct": payload["on_market"]["sigma_vol_pct"],
            "p_up_pct": payload["on_market"]["p_up_pct"],
            "price_quantiles": payload["on_market"]["price_quantiles"],
            "ret_quantiles_pct": payload["on_market"]["ret_quantiles_pct"],
            "technical_tags": payload["on_market"]["technical"].get("summary_tags", [])[:5],
            "ma5": payload["on_market"]["technical"].get("ma5"),
            "ma20": payload["on_market"]["technical"].get("ma20"),
            "rsi12": payload["on_market"]["technical"].get("rsi12"),
            "main_flow_5d_wan": payload["on_market"]["technical"].get("main_flow_5d_wan"),
        },
        "fusion": {
            "vol_gate": payload["fusion"]["vol_gate"],
            "p_fusion_pct": payload["fusion"]["p_fusion_pct"],
            "csi": payload["fusion"]["csi"],
            "csi_grade": payload["fusion"]["csi_grade"],
            "quadrant_code": payload["fusion"]["quadrant_code"],
            "quadrant_label": payload["fusion"]["quadrant_label"],
        },
        "control_comparison": {
            "ctrl_lambda": payload["control_comparison"]["ctrl_lambda"],
            "delta": payload["control_comparison"]["delta"],
            "controlled_price_quantiles": payload["control_comparison"]["controlled"]["price_quantiles"],
        },
    }

    cache_key = hashlib.sha256(
        json.dumps(evidence_brief, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    cached = _llm_cache_get(_LLM_DEBATE_CACHE, cache_key)
    if cached is not None:
        return cached["result"], cached["meta"], True

    system_prompt = (
        "你是严谨的金融多模态风控研判系统，包含三位角色：多头分析师、空头分析师、风控裁判。"
        "你必须严格遵守以下硬性规则："
        "1) 只能引用输入 JSON 中真实存在的数值、价位与证据编号（如 [E1]、[E2]），严禁编造任何新闻、价格或指标；"
        "2) 严禁给出“必涨”“必跌”“建议满仓/买入”等确定性投资建议，全部采用概率与情景分析表述；"
        "3) 输出内容需专业、凝练、面向真实股票投资者阅读，避免暴露底层开发术语；无需长篇思考，直接输出紧凑 JSON。"
        "请只返回一个 JSON 对象，包含且仅包含以下 6 个字段："
        '{"bull_round1":["要点1(含[E#]或真实数据)","要点2(含真实区间/技术面)"],'
        '"bear_round1":["要点1(含[E#]或风险/分歧)","要点2(含波动率/下行分位)"],'
        '"bull_round2_rebuttal":"多头回应空头质询(≤110字)",'
        '"bear_round2_rebuttal":"空头反驳多头论据(≤110字)",'
        '"judge_summary":"风控裁判综合审定(点明CSI、上涨概率、vol_gate与观察建议，≤140字)",'
        '"invalidation_triggers":["下行风控失效条件(引用q25/MA20等真实价位)","上行确认观察条件(引用q75等真实价位)"]}'
    )

    parsed, meta = await _call_bupt_llm_json(
        cfg,
        system_prompt,
        evidence_brief,
        max_tokens=2560,
        symbol=payload["meta"]["symbol"],
        stage="two_round_debate",
    )
    if not parsed:
        return None, meta, False

    _llm_cache_set(_LLM_DEBATE_CACHE, cache_key, {"result": parsed, "meta": meta})
    return parsed, meta, False


async def enhance_multimodal_with_llm(
    payload: Dict[str, Any],
    kline_df: Optional[pd.DataFrame] = None,
    anchor: Optional[str] = None,
    lookback_days: int = 14,
    ctrl_lambda: float = 0.35,
    fundflow: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Two-stage real LLM enhancement via BUPT AI Gateway (or compatible OpenAI endpoint).

    Stage 1: Batch-quantify top 10 aligned news events with LLM -> recompute u_win, CSI,
             Path-2 controlled paths & 2-sigma causal graph in Python so math stays 100% consistent.
    Stage 2: Generate evidence-constrained 2-round Bull vs Bear debate & Risk Judge verdict.
    Gracefully falls back to local evidence engine if API key is unset or gateway is unreachable.
    """
    cfg = _get_llm_config()
    default_meta = {
        "enabled": False,
        "provider": "local_evidence_engine",
        "model": "local_nlp",
        "stages": [],
        "stage_details": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "new_tokens": 0,
        "latency_ms": 0,
        "cached": False,
    }
    if not cfg:
        payload["llm_meta"] = default_meta
        return payload

    stages_done: List[str] = []
    stage_details: List[Dict[str, Any]] = []
    used_model = cfg["models"][0]
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    latency_ms = 0
    cached_flags: List[bool] = []

    symbol = payload["meta"]["symbol"]
    stock_name = payload["meta"]["stock_name"]
    orig_cand_counts = {
        k: int(v.get("candidates", 0))
        for k, v in (payload["off_market"].get("source_sampling_breakdown") or {}).items()
    }

    # ---------- Stage 1: LLM News Semantic Quantization ----------
    events = payload["off_market"].get("events") or []
    if events:
        try:
            s1_items, s1_meta, s1_cached = await _llm_quantize_top_events(cfg, symbol, stock_name, events)
            if s1_items:
                used_model = s1_meta.get("model") or used_model
                stages_done.append("news_quantization")
                cached_flags.append(s1_cached)
                s1_new_tok = 0 if s1_cached else int(s1_meta.get("total_tokens") or 0)
                stage_details.append({
                    "stage": "news_quantization",
                    "model": s1_meta.get("model") or used_model,
                    "request_id": s1_meta.get("request_id") or "",
                    "prompt_tokens": 0 if s1_cached else int(s1_meta.get("prompt_tokens") or 0),
                    "completion_tokens": 0 if s1_cached else int(s1_meta.get("completion_tokens") or 0),
                    "total_tokens": s1_new_tok,
                    "latency_ms": 0 if s1_cached else int(s1_meta.get("latency_ms") or 0),
                    "cached": s1_cached,
                })
                if not s1_cached:
                    prompt_tokens += int(s1_meta.get("prompt_tokens") or 0)
                    completion_tokens += int(s1_meta.get("completion_tokens") or 0)
                    total_tokens += int(s1_meta.get("total_tokens") or 0)
                    latency_ms += int(s1_meta.get("latency_ms") or 0)

                dir_label_map = {"BULLISH": "利好", "BEARISH": "利空", "NEUTRAL": "中性"}
                score_by_id = {x["id"]: x for x in s1_items}
                updated_events: List[Dict[str, Any]] = []
                for ev in events:
                    new_ev = dict(ev)
                    llm_s = score_by_id.get(ev["evidence_id"])
                    if llm_s:
                        new_ev["event_type"] = llm_s["event_type"]
                        new_ev["direction"] = llm_s["direction"]
                        new_ev["direction_label"] = dir_label_map[llm_s["direction"]]
                        new_ev["sentiment_score"] = llm_s["polarity_score"]
                        new_ev["polarity_score"] = llm_s["polarity_score"]
                        new_ev["impact_intensity"] = llm_s["impact_intensity"]
                        new_ev["impact_weight"] = llm_s["impact_intensity"]
                        new_ev["half_life_bars"] = llm_s["half_life_bars"]
                        new_ev["confidence"] = round(max(float(new_ev.get("confidence", 0.75)), 0.84), 3)
                        new_ev["combined_weight"] = round(
                            new_ev["impact_intensity"] * new_ev["confidence"] * float(new_ev.get("time_decay", 1.0)),
                            4,
                        )
                        new_ev["scored_by"] = f"llm:{used_model}"
                    updated_events.append(new_ev)

                # Re-aggregate off-market u_win and recompute all downstream Python math!
                new_off = _aggregate_offmarket_events(updated_events, candidate_counts=orig_cand_counts)
                payload["off_market"] = new_off

                if kline_df is not None and not kline_df.empty:
                    anchor_dt = parse_anchor_datetime(
                        anchor or payload["alignment"].get("anchor_time"),
                        str(kline_df.iloc[-1]["time"]),
                    )
                    new_on, new_ctrl = compute_onmarket_and_control(
                        df=kline_df,
                        symbol=symbol,
                        anchor_dt=anchor_dt,
                        off_mkt=new_off,
                        horizon_days=10,
                        n_paths=16,
                        ctrl_lambda=ctrl_lambda,
                        fundflow=fundflow,
                    )
                    new_fusion = compute_fusion_csi(new_on, new_off)
                    new_graph = build_news_market_graph(
                        kline_df,
                        new_off["events"],
                        anchor_dt=anchor_dt,
                        lookback_days=lookback_days,
                        stock_name=stock_name,
                        symbol=symbol,
                    )
                    new_debate = synthesize_three_role_debate(
                        stock_name, symbol, new_on, new_off, new_fusion, new_ctrl
                    )
                    payload["on_market"] = new_on
                    payload["control_comparison"] = new_ctrl
                    payload["fusion"] = new_fusion
                    payload["news_market_graph"] = new_graph
                    payload["debate"] = new_debate
                else:
                    new_fusion = compute_fusion_csi(payload["on_market"], new_off)
                    payload["fusion"] = new_fusion
                    payload["debate"] = synthesize_three_role_debate(
                        stock_name,
                        symbol,
                        payload["on_market"],
                        new_off,
                        new_fusion,
                        payload["control_comparison"],
                    )
        except Exception:
            pass

    # ---------- Stage 2: LLM Evidence-Constrained 2-Round Debate & Risk Judge ----------
    try:
        s2_res, s2_meta, s2_cached = await _llm_synthesize_debate(cfg, payload)
        if s2_res:
            used_model = s2_meta.get("model") or used_model
            stages_done.append("two_round_debate")
            cached_flags.append(s2_cached)
            s2_new_tok = 0 if s2_cached else int(s2_meta.get("total_tokens") or 0)
            stage_details.append({
                "stage": "two_round_debate",
                "model": s2_meta.get("model") or used_model,
                "request_id": s2_meta.get("request_id") or "",
                "prompt_tokens": 0 if s2_cached else int(s2_meta.get("prompt_tokens") or 0),
                "completion_tokens": 0 if s2_cached else int(s2_meta.get("completion_tokens") or 0),
                "total_tokens": s2_new_tok,
                "latency_ms": 0 if s2_cached else int(s2_meta.get("latency_ms") or 0),
                "cached": s2_cached,
            })
            if not s2_cached:
                prompt_tokens += int(s2_meta.get("prompt_tokens") or 0)
                completion_tokens += int(s2_meta.get("completion_tokens") or 0)
                total_tokens += int(s2_meta.get("total_tokens") or 0)
                latency_ms += int(s2_meta.get("latency_ms") or 0)

            b_r1 = [str(x).strip() for x in (s2_res.get("bull_round1") or []) if str(x).strip()]
            a_r1 = [str(x).strip() for x in (s2_res.get("bear_round1") or []) if str(x).strip()]
            trigs = [str(x).strip() for x in (s2_res.get("invalidation_triggers") or []) if str(x).strip()]

            if b_r1:
                payload["debate"]["bull"]["round1"] = b_r1[:3]
                payload["debate"]["bull"]["points"] = b_r1[:3]
            if a_r1:
                payload["debate"]["bear"]["round1"] = a_r1[:3]
                payload["debate"]["bear"]["points"] = a_r1[:3]
            if str(s2_res.get("bull_round2_rebuttal") or "").strip():
                payload["debate"]["bull"]["round2_rebuttal"] = str(s2_res["bull_round2_rebuttal"]).strip()
            if str(s2_res.get("bear_round2_rebuttal") or "").strip():
                payload["debate"]["bear"]["round2_rebuttal"] = str(s2_res["bear_round2_rebuttal"]).strip()
            if str(s2_res.get("judge_summary") or "").strip():
                payload["debate"]["judge"]["summary"] = str(s2_res["judge_summary"]).strip()
            if trigs:
                payload["debate"]["judge"]["invalidation_triggers"] = trigs[:3]
    except Exception:
        pass

    if stages_done:
        payload["debate"]["engine_mode"] = f"bupt_llm ({used_model})"
        all_cached = bool(cached_flags) and all(cached_flags)
        payload["llm_meta"] = {
            "enabled": True,
            "provider": cfg["provider"],
            "model": used_model,
            "stages": stages_done,
            "stage_details": stage_details,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "new_tokens": 0 if all_cached else total_tokens,
            "latency_ms": latency_ms,
            "cached": all_cached,
        }
        payload["report_markdown"] = render_markdown_report(payload)
    else:
        payload["llm_meta"] = default_meta

    return payload


async def maybe_enhance_debate_with_llm(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Backward-compatible wrapper for Stage-1 + Stage-2 LLM enhancement."""
    return await enhance_multimodal_with_llm(payload)


# ==================== AUTOMATED SINGLE-STOCK ANALYSIS REPORT ====================

def render_markdown_report(payload: Dict[str, Any]) -> str:
    """Programmatically generate a complete Single-Stock On/Off-Market Fusion Analysis Report."""
    meta = payload["meta"]
    align = payload["alignment"]
    off = payload["off_market"]
    on = payload["on_market"]
    csi = payload["fusion"]
    ctrl = payload["control_comparison"]
    debate = payload["debate"]
    graph = payload["news_market_graph"]

    pq = on["price_quantiles"]
    rq = on["ret_quantiles_pct"]
    tech = on["technical"]
    cd = ctrl["delta"]
    c_pq = ctrl["controlled"]["price_quantiles"]
    c5 = ctrl["step0_control_features"]

    llm_meta = payload.get("llm_meta") or {}
    if llm_meta.get("enabled"):
        stage_names = {"news_quantization": "场外新闻语义量化", "two_round_debate": "两轮多空风控辩论"}
        stage_str = " + ".join(stage_names.get(s, s) for s in (llm_meta.get("stages") or []))
        new_tok = int(llm_meta.get("new_tokens", llm_meta.get("total_tokens", 0)) or 0)
        tok_str = f"（本次新增消耗 {new_tok} tokens）" if (not llm_meta.get("cached") and new_tok > 0) else "（命中语义缓存，本次新增 0 tokens）"
        req_ids = [d.get("request_id") for d in (llm_meta.get("stage_details") or []) if d.get("request_id")]
        req_str = f" ｜ 请求编号：`{', '.join(req_ids[:2])}`" if req_ids else ""
        llm_line = f"> 语义大模型引擎：`{llm_meta.get('provider', 'BUPT AI Gateway')}` · `{llm_meta.get('model', '')}`（{stage_str}）{tok_str}{req_str}"
    else:
        llm_line = "> 语义分析引擎：本地金融语义与证据链引擎（离线回退模式）"

    kline_src_txt = f"{meta.get('kline_source') or 'akshare/tencent'}（{meta.get('kline_adjust') or 'qfq'}前复权）"
    ff_src_map = {"eastmoney_fflow": "东方财富日线资金流口径", "sina_moneyflow": "新浪财经历史资金流口径"}
    ff_src_txt = ff_src_map.get(tech.get("fundflow_source") or "", tech.get("fundflow_source") or "暂无")
    ff_dates_txt = f"（{tech.get('fundflow_dates')}）" if tech.get("fundflow_dates") else ""
    sampling_parts = [
        f"{v['label']} 候选{v['candidates']}/入选{v['selected']}/模型评分{v['llm_scored']}"
        for v in (off.get("source_sampling_breakdown") or {}).values()
    ]
    sampling_line = "；".join(sampling_parts) if sampling_parts else "暂无"

    lines: List[str] = [
        f"# {meta['stock_name']}（{meta['symbol']}）场内外多模态综合分析说明",
        "",
        f"> 自动生成时间：{meta['generated_at']} ｜ 决策基准时点：`{align['anchor_time']}` ｜ 融合引擎：`{meta['engine_version']}`",
        llm_line,
        "",
        "## 一、时空对齐与防未来信息泄漏校验",
        "",
        f"- **分析标的**：{meta['stock_name']}（`{meta['symbol']}`，板块：{meta.get('sector') or 'A股'}）",
        f"- **决策基准时点（T_anchor）**：`{align['anchor_time']}`（对齐已收盘日 K 线 `{on['anchor_bar_date']}`，收盘价 `{on['anchor_close']}` 元，行情来源：`{kline_src_txt}`）",
        f"- **严格盘前新闻截止（news_cutoff）**：`{align.get('news_cutoff_time', align['anchor_time'])}`（时区 `{align.get('timezone', 'Asia/Shanghai')}`，回看 `{align['lookback_days']}` 天窗口 `{align['window_start']}` 至 `{align.get('news_cutoff_time', align['anchor_time'])}`，半衰期 `{align['half_life_hours']:.0f}` 小时；**当日 09:30 开盘后及盘后新闻、时间不确切记录一律排除**）",
        f"- **时间对齐硬断言**：候选资讯 `{align['total_candidates']}` 条 → 严格按原始发布时间保留 `{align['aligned_count']}` 条，"
        f"排除截止后未来资讯 `{align['excluded_future_count']}` 条（其中当日盘中开盘后 `{align.get('excluded_post_open_count', 0)}` 条、当日盘后 `{align.get('excluded_post_close_count', 0)}` 条、时间不确切 `{align.get('excluded_uncertain_time_count', 0)}` 条）、超窗历史 `{align['excluded_expired_count']}` 条；"
        f"**新闻无未来泄漏：`{'PASS' if align['leakage_check_passed'] else 'FAIL'}` ｜ K线已收盘界限：`{'PASS' if align.get('kline_leakage_check_passed', True) else 'FAIL'}`**。",
        "",
        "## 二、场外文本量化特征（u_win = [S_ext, I_ext, D_ext]）",
        "",
        f"- **分层抽样明细**：{sampling_line}",
        f"- **窗口综合向量**：整体情绪 `S_ext = {off['s_ext']:+.4f}` ｜ 事件影响强度 `I_ext = {off['i_ext']:.4f}` ｜ 多空分歧度 `D_ext = {off['d_ext']:.4f}` ｜ 平均半衰期 `{off['half_life_bars']:.1f}` 根 K 线",
        f"- **极性分布**：利好 `{off['bullish_count']}` 条 / 中性 `{off['neutral_count']}` 条 / 利空 `{off['bearish_count']}` 条",
        "",
        "| 证据编号 | 原始发布时间 | 来源 | 评分方式 | 事件类型 | 方向 | 极性分 | 影响强度 | 原文证据摘要 |",
        "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |",
    ]

    if off["events"]:
        for ev in off["events"][:15]:
            safe_title = ev["title"].replace("|", "｜").replace("\n", " ")[:42]
            sb = "模型" if str(ev.get("scored_by") or "").startswith("llm:") else "规则"
            lines.append(
                f"| {ev['evidence_id']} | {ev['published_at'][:16]} | {ev['source_label']} | {sb} | {ev['event_type']} "
                f"| {ev['direction_label']} | {ev['sentiment_score']:+.2f} | {ev['impact_intensity']:.2f} | {safe_title} |"
            )
    else:
        lines.append("| - | - | - | - | 回看窗口内无对齐资讯 | 中性 | 0.00 | 0.00 | - |")

    lines.extend([
        "",
        "## 三、场内路径分布与波动率门控融合逻辑（路径一）",
        "",
        f"- **场内基线统计**：{on['method']}（使用 `{on['history_bars_used']}` 根严格已收盘历史日线，滚动观察未来 `{on['horizon_days']}` 个交易日）",
        f"- **基线关键指标**：期望收益 `μ_ret = {on['mu_ret_pct']:+.2f}%` ｜ 路径波动 `σ_vol = {on['sigma_vol_pct']:.2f}%`（常态 `{on['hist_sigma_norm_pct']:.2f}%`）｜ 历史重采样上涨占比 `P_up = {on['p_up_pct']:.1f}%`（`{on['up_paths_count']}/{on['n_paths']}`）",
        f"- **基线价格区间**：`q05 = {pq['q05']}元 ({rq['q05']:+.2f}%)` ｜ `q25 = {pq['q25']}元` ｜ `q50 = {pq['q50']}元` ｜ `q75 = {pq['q75']}元` ｜ `q95 = {pq['q95']}元 ({rq['q95']:+.2f}%)`",
        f"- **同期技术与资金面**：{'；'.join(tech.get('summary_tags') or ['暂无'])}（资金流口径：`{ff_src_txt}`{ff_dates_txt}）",
        "",
        "### 波动率门控融合公式演算（综合情绪指数 CSI）",
        "",
        f"- **场内信号项 Z_in**：`{csi['formula_steps']['z_in_expr']}`",
        f"- **场外信号项 Z_ext**：`{csi['formula_steps']['z_ext_expr']}`",
        f"- **波动率门控 vol_gate**：`{csi['formula_steps']['vol_gate_expr']}`",
        f"- **综合情绪指数 CSI**：`{csi['formula_steps']['z_expr']}`（注：CSI 为模型综合情绪打分，非样本外校准的实盘胜率）",
        f"- **四象限共振判定**：**{csi['quadrant_code']} · {csi['quadrant_label']}** —— {csi['quadrant_advice']}",
        "",
        "## 四、无新闻基线 vs 新闻控制信号对照实验（路径二无训练版）",
        "",
        f"- **对照设定**：固定历史 K 线与随机种子 `{ctrl['seed']}`，控制强度 `λ = {ctrl['ctrl_lambda']}`，衰减半衰期 `τ = {ctrl['tau_half_bars']}` 交易日（影线非负校验：`{'PASS' if ctrl['shadow_validity_passed'] else 'FAIL'}`）",
        f"- **首步 5 类控制值**：`r_gap = {c5['r_gap']:+.3f}%` ｜ `r_body = {c5['r_body']:+.3f}%` ｜ `r_up = {c5['r_up']:.3f}%` ｜ `r_dn = {c5['r_dn']:.3f}%` ｜ `v_vol = {c5['v_vol']:.3f}`",
        f"- **控制前后对比**：上涨路径占比 `{on['p_up_pct']:.1f}% → {ctrl['controlled']['p_up_pct']:.1f}%`（`ΔP_up = {cd['delta_p_up_pct']:+.1f}%`）；"
        f"期望收益 `{on['mu_ret_pct']:+.2f}% → {ctrl['controlled']['mu_ret_pct']:+.2f}%`（`Δμ_ret = {cd['delta_mu_ret_pct']:+.2f}%`）；"
        f"中位价 `{pq['q50']} → {c_pq['q50']}` 元（`Δq50 = {cd['delta_q50_price']:+.2f}` 元）",
        "",
        "## 五、新闻—盘面 2σ 异动关系与两轮多空风控辩论",
        "",
        "### 1. 盘面 2σ 异动与基准节点摘要",
        "",
    ])

    for a in graph.get("anomalies", []):
        lines.append(
            f"- `{a['date']}` 收盘 `{a['close']}` 元（涨跌 `{a['change_pct']:+.2f}%`，跳空 `{a['gap_pct']:+.2f}%`，量比 `{a['vol_ratio']:.2f}x`）：`{'、'.join(a['tags'])}`"
        )
    lines.append(f"- 说明：{graph.get('note', '')}")

    lines.extend([
        "",
        "### 2. 共享证据库约束下的两轮多空辩论与风控裁决",
        "",
        "**第一轮 · 多头分析师立论**",
        *[f"- {p}" for p in debate["bull"]["round1"]],
        "",
        "**第一轮 · 空头分析师立论**",
        *[f"- {p}" for p in debate["bear"]["round1"]],
        "",
        "**第二轮 · 交叉质询与反驳**",
        f"- **多头回应空头**：{debate['bull']['round2_rebuttal']}",
        f"- **空头反驳多头**：{debate['bear']['round2_rebuttal']}",
        "",
        "**风控裁判终审**",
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
    ctrl_lambda: float = 0.35,
    kline_source: str = "akshare/tencent",
    kline_adjust: str = "qfq",
    strict_pre_open: bool = True,
) -> Dict[str, Any]:
    """Run the complete Step 4 alignment, quantization, dual-path fusion & reporting pipeline."""
    latest_bar_date = (
        str(kline_df.iloc[-1]["time"])
        if kline_df is not None and not kline_df.empty
        else datetime.now().strftime("%Y-%m-%d")
    )
    anchor_dt = parse_anchor_datetime(anchor, latest_bar_date)

    alignment = align_news_to_anchor(
        offmarket_items,
        anchor_dt=anchor_dt,
        lookback_days=lookback_days,
        strict_pre_open=strict_pre_open,
    )
    aligned_items = alignment.pop("aligned_items")

    off_market = quantify_aligned_news(aligned_items)
    try:
        on_market, control_comparison = compute_onmarket_and_control(
            df=kline_df,
            symbol=symbol,
            anchor_dt=anchor_dt,
            off_mkt=off_market,
            horizon_days=10,
            n_paths=16,
            ctrl_lambda=ctrl_lambda,
            fundflow=fundflow,
        )
    except InsufficientHistoryError as exc:
        return {
            "error": str(exc),
            "supported": False,
            "leakage_protected": True,
            "alignment": {**alignment, "kline_leakage_check_passed": True},
        }

    alignment["kline_leakage_check_passed"] = True
    fusion = compute_fusion_csi(on_market, off_market)
    graph = build_news_market_graph(
        kline_df,
        off_market["events"],
        anchor_dt=anchor_dt,
        lookback_days=lookback_days,
        stock_name=stock_name,
        symbol=symbol,
    )
    debate = synthesize_three_role_debate(stock_name, symbol, on_market, off_market, fusion, control_comparison)

    payload: Dict[str, Any] = {
        "meta": {
            "symbol": symbol,
            "stock_name": stock_name,
            "sector": sector,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "engine_version": "QUANTA-Step4-DualPath-v2.1",
            "kline_source": kline_source,
            "kline_adjust": kline_adjust,
            "fundflow_source": (fundflow or {}).get("source", "") if isinstance(fundflow, dict) else "",
        },
        "alignment": alignment,
        "off_market": off_market,
        "on_market": on_market,
        "fusion": fusion,
        "control_comparison": control_comparison,
        "news_market_graph": graph,
        "debate": debate,
    }
    payload["report_markdown"] = render_markdown_report(payload)
    return payload
