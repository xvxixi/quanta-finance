"""Single-process Uvicorn web jobs. No disk writes and no synthetic results."""
import asyncio
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi.responses import JSONResponse

if __package__:
    from . import fusion_engine as engine
else:
    import fusion_engine as engine


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
REUSE_SECONDS = 600
JOB_TIMEOUT = 480
MAX_JOBS = 32
MAX_ACTIVE = 6


@dataclass
class Job:
    key: tuple
    id: str = field(default_factory=lambda: secrets.token_hex(16))
    started: float = field(default_factory=time.monotonic)
    phase: str = "正在对齐行情与资讯"
    task: object = None
    result: dict = None
    error: str = ""
    finished: float = None
    preview: dict = None


jobs = {}


def _reply(code=200, **fields):
    return JSONResponse(fields, status_code=code, headers={"Cache-Control": "no-store"})


def _valid(p, key):
    symbol, anchor, days, strength, model, _ = key
    m, a, llm = p["meta"], p["alignment"], p["llm_meta"]
    events = p["off_market"]["events"]
    rows = llm["stage_details"]
    return (m["symbol"] == symbol and m["engine_version"] == "QUANTA-Step4-DeepSeekOnly-v3"
            and a["lookback_days"] == days and a["leakage_check_passed"] and a["kline_leakage_check_passed"]
            and p["control_comparison"]["ctrl_lambda"] == strength
            and p["debate"]["engine_mode"] == "deepseek_only"
            and llm["enabled"] and llm["model"] == model and llm["stages"] == engine.STAGES
            and rows and rows[-1]["stage"] == engine.STAGES[1] and rows[-1]["status"] == "ok"
            and events and all(e["scored_by"] == "llm:" + model for e in events)
            and {e["evidence_id"] for e in events} ==
            {i for r in rows if r["status"] == "ok" and r["stage"] == engine.STAGES[0]
             for i in r["evidence_ids"]})


def _cli_preview(key):
    # A previous CLI run can only be a labelled preview, never a new success.
    symbol, anchor, *_ = key
    if anchor or not re.fullmatch(r"(?:SH|SZ|BJ)[0-9]{6}", symbol):
        return None
    for path in sorted(OUTPUTS.glob(f"metrics_{symbol}_????-??-??.json"), reverse=True)[:3]:
        try:
            p = json.loads(path.read_text(encoding="utf-8"))
            if not _valid(p, key):
                continue
            dt = datetime.fromisoformat(p["meta"]["generated_at"])
            if not 0 <= (datetime.now() - dt).total_seconds() < 86400:
                continue
            report = engine.render_markdown_report(p)
            if report != path.with_name(path.name.replace("metrics_", "analysis_")).with_suffix(".md").read_text(encoding="utf-8"):
                continue
            p["report_markdown"] = report
            return p
        except (OSError, ValueError, LookupError, TypeError, AttributeError, engine.AnalysisError):
            continue


def _view(p):
    return {**p, "llm_meta": {**p["llm_meta"], "cached": True, "new_tokens": 0}}


def _status(job, initial=False, reused=False):
    if job.error:
        return _reply(200, state="failed", error=job.error)
    if job.result is not None:
        return _reply(state="done", result=_view(job.result) if reused else job.result)
    return _reply(202, state="running", id=job.id, phase=job.phase,
                  seconds=int(time.monotonic() - job.started),
                  preview=_view(job.preview) if initial and job.preview else None)


def poll(job_id):
    if job_id not in jobs:
        return _reply(404, error="研判任务已过期或服务已重启，请重新研判。")
    return _status(jobs[job_id])


async def _run(job, compute, refresh):
    sym, anchor, days, strength, *_ = job.key
    token = engine.web_progress.set(lambda phase: setattr(job, "phase", phase))
    try:
        p = await asyncio.wait_for(compute(symbol=sym, anchor=anchor, lookback_days=days,
                                           ctrl_lambda=strength, refresh_intel=refresh),
                                   timeout=JOB_TIMEOUT)
        if p.get("error"):
            job.error = p["error"]
        elif _valid(p, job.key) and p.get("report_markdown"):
            json.dumps(p, allow_nan=False)
            job.result = p
        else:
            job.error = "DeepSeek 结果未通过完整性校验。"
    except asyncio.TimeoutError:
        job.error = "本次研判超过 8 分钟，已停止等待，未生成新报告。"
    except Exception:
        job.error = "研判处理异常，未生成新报告，请检查服务器日志。"
        import logging
        logging.getLogger("uvicorn.error").exception("QUANTA analysis failed for %s", sym)
    finally:
        engine.web_progress.reset(token)
        job.finished = time.monotonic()
        job.preview = None


def start(compute, symbol, anchor, days, strength, refresh):
    # No await between lookup and registration. Concurrent tabs join the same task.
    try:
        cfg = engine._get_llm_config()
    except engine.AnalysisError as exc:
        return _reply(503, error=exc.response()["error"])
    now = time.monotonic()
    key = (symbol, anchor.strip(), days, strength, cfg["model"], cfg["base_url"])
    for uid, item in list(jobs.items()):
        if item.finished is not None and now - item.finished > 3600:
            del jobs[uid]
    last = next((j for j in reversed(jobs.values()) if j.key == key), None)
    if last and last.finished is None:
        return _status(last, initial=True)
    if last and last.result and not refresh and now - last.finished < REUSE_SECONDS:
        dt = datetime.fromisoformat(last.result["meta"]["generated_at"])
        current = datetime.now()
        if anchor or (dt.date() == current.date() and (dt.hour < 15) == (current.hour < 15)):
            return _status(last, reused=True)
    if sum(j.finished is None for j in jobs.values()) >= MAX_ACTIVE:
        return _reply(429, error="已有多只股票正在研判，请稍后再试。")
    while len(jobs) >= MAX_JOBS:
        del jobs[next(uid for uid, j in jobs.items() if j.finished is not None)]
    job = Job(key)
    if not refresh:
        job.preview = last.result if last else _cli_preview(key)
    jobs[job.id] = job
    job.task = asyncio.create_task(_run(job, compute, refresh))
    return _status(job, initial=True)
