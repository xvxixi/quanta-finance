#!/usr/bin/env python3
"""One-command CLI runner for QUANTA Step 4 Multimodal Alignment, Dual-Path Fusion & Reporting.

Usage:
    python3 run_analysis.py --code 300750.SZ --lookback 14 --ctrl-lambda 0.35
    python3 run_analysis.py --code 600519.SH --anchor "2026-12-10 15:00" --ctrl-lambda 0.0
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
        ctrl_lambda=args.ctrl_lambda,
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
    ctrl = payload["control_comparison"]
    cd = ctrl["delta"]
    llm = payload.get("llm_meta") or {}

    print("=" * 72)
    print(f"QUANTA Step 4 双路径多模态研判完成：{payload['meta']['stock_name']} ({sym})")
    if llm.get("enabled"):
        print(f"大模型引擎   : {llm.get('provider')} · {llm.get('model')} | 阶段={','.join(llm.get('stages', []))} | tokens={llm.get('total_tokens', 0)}")
    else:
        print("大模型引擎   : 本地金融语义引擎（未配置 API Key 或网关不可达时自动回退）")
    print(f"决策基准时点 : {align['anchor_time']} (对齐K线: {bar_date}, 收盘: {on['anchor_close']})")
    print(f"时间对齐校验 : 保留 {align['aligned_count']} 条 / 过滤未来 {align['excluded_future_count']} 条 / 断言: {'PASS' if align['leakage_check_passed'] else 'FAIL'}")
    print(f"场外窗口向量 : S_ext={off['s_ext']:+.4f} | I_ext={off['i_ext']:.4f} | D_ext={off['d_ext']:.4f} | τ={off['half_life_bars']}日")
    print(f"路径一门控融合: vol_gate={csi['vol_gate']:.3f} | 综合上涨概率={csi['p_fusion_pct']:.1f}% | CSI={csi['csi']}/100 ({csi['csi_grade']} · {csi['quadrant_label']})")
    print(f"路径二控制对照: λ={ctrl['ctrl_lambda']} | ΔP_up={cd['delta_p_up_pct']:+.1f}% | Δμ_ret={cd['delta_mu_ret_pct']:+.2f}% | Δq50={cd['delta_q50_price']:+.2f}元 | 回退校验={'PASS' if ctrl['fallback_check_passed'] else 'FAIL'}")
    print(f"输出分析说明 : {md_path}")
    print(f"输出数据证据 : {json_path}")
    print("=" * 72)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="QUANTA Step 4 Dual-Path Multimodal Alignment & Fusion CLI")
    parser.add_argument("--code", default="300750.SZ", help="A-share code, e.g. 300750.SZ or SH600519")
    parser.add_argument("--anchor", default="", help='Decision anchor timestamp, e.g. "2026-12-10 15:00"')
    parser.add_argument("--lookback", type=int, default=14, help="News lookback window in days (default: 14)")
    parser.add_argument("--ctrl-lambda", type=float, default=0.35, help="Path-2 control strength lambda in [0.0, 0.6] (default: 0.35)")
    parser.add_argument("--refresh", action="store_true", help="Force live off-market crawl before fusion")
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"), help="Directory to save report and metrics.json")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
