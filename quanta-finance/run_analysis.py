#!/usr/bin/env python3
"""One-command CLI runner for QUANTA Multimodal Stock Alignment, Fusion & Reporting.

Usage:
    python3 run_analysis.py --code 300750.SZ --lookback 14
    python3 run_analysis.py --code 600519.SH --anchor "2026-12-08 15:00" --lookback 14
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

os.environ["QUANTA_DISABLE_SCHEDULER"] = "1"
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import compute_fusion_payload


async def _run(args: argparse.Namespace) -> int:
    payload = await compute_fusion_payload(
        symbol=args.code,
        anchor=args.anchor or "",
        lookback_days=args.lookback,
        refresh_intel=args.refresh,
    )
    if payload.get("error"):
        print(f"[ERROR] {payload['error']}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sym = payload["meta"]["symbol"]
    bar_date = payload["on_market"]["anchor_bar_date"]
    md_path = out_dir / f"analysis_{sym}_{bar_date}.md"
    json_path = out_dir / f"metrics_{sym}_{bar_date}.json"

    md_path.write_text(payload["report_markdown"], encoding="utf-8")
    metrics_obj = {k: v for k, v in payload.items() if k != "report_markdown"}
    json_path.write_text(json.dumps(metrics_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    align = payload["alignment"]
    off = payload["off_market"]
    on = payload["on_market"]
    csi = payload["fusion"]

    print("=" * 68)
    print(f"QUANTA 多模态研判完成：{payload['meta']['stock_name']} ({sym})")
    print(f"决策基准时点 : {align['anchor_time']} (对齐K线: {bar_date}, 收盘: {on['anchor_close']})")
    print(f"时间对齐校验 : 保留 {align['aligned_count']} 条 / 过滤未来 {align['excluded_future_count']} 条 / 断言: {'PASS' if align['leakage_check_passed'] else 'FAIL'}")
    print(f"场外情绪量化 : S_ext = {off['s_ext']:+.4f} | 置信度 = {off['confidence_ext']:.3f} | 分歧度 = {off['disagreement_ext']:.3f}")
    print(f"场内路径统计 : mu_ret = {on['mu_ret_pct']:+.2f}% | sigma = {on['sigma_vol_pct']:.2f}% | P_up = {on['p_up_pct']:.1f}% | q05~q95 = {on['price_quantiles']['q05']}~{on['price_quantiles']['q95']}")
    print(f"融合情绪指数 : CSI = {csi['csi']}/100 ({csi['quadrant_label']})")
    print(f"输出分析报告 : {md_path}")
    print(f"输出数据证据 : {json_path}")
    print("=" * 68)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="QUANTA Single-Stock Multimodal Alignment & Fusion CLI")
    parser.add_argument("--code", default="300750.SZ", help="A-share code, e.g. 300750.SZ or SH600519")
    parser.add_argument("--anchor", default="", help='Decision anchor timestamp, e.g. "2026-12-10 15:00"')
    parser.add_argument("--lookback", type=int, default=14, help="News lookback window in days (default: 14)")
    parser.add_argument("--refresh", action="store_true", help="Force live off-market crawl before fusion")
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"), help="Directory to save report and metrics.json")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
