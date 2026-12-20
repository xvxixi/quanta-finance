"""Offline tests. No school network, real keys, external market services or paid requests."""
import asyncio
import tempfile
from pathlib import Path
import json
import os
import unittest
from collections import deque
from unittest.mock import AsyncMock, patch

import httpx
import pandas as pd

from backend import main, fusion_engine as engine


class StrictAnalysis(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = {"BUPT_API_KEY": "test-only", "BUPT_LLM_BASE_URL": "https://gateway.invalid/v1",
               "BUPT_LLM_MODEL": "deepseek-test", "QUANTA_LLM_RPM": "100"}
        self.enterContext(patch.dict(os.environ, env))
        self.enterContext(patch.object(engine, "_DOTENV_LOADED", True))
        self.enterContext(patch.object(engine, "_LLM_CALL_TIMESTAMPS", deque()))
        self.log = self.enterContext(patch.object(engine, "_append_llm_audit_log"))
        days = pd.bdate_range(end="2026-12-18", periods=50)
        prices = [100 + i % 7 for i in range(len(days))]
        bars = pd.DataFrame(dict(time=days.strftime("%Y-%m-%d"), open=prices, close=prices,
                                 low=[n-1 for n in prices], high=[n+2 for n in prices],
                                 volume=[10000]*len(days), amount=[1000000]*len(days)))
        self.items = [dict(title=f"宁德时代公告 {i}", published_at="2026-12-17 12:00:00",
                           source_type="announcement") for i in range(12)]
        self.items.append(dict(title="宁德时代盘后新闻", published_at="2026-12-18 18:00:00"))
        self.enterContext(patch.object(main.intel_store, "init_db"))
        self.enterContext(patch.object(main.intel_store, "query_intel_items", return_value=self.items))
        self.enterContext(patch.object(main.intel_fetcher, "crawl_offmarket_intel", AsyncMock(return_value={})))
        for method, result in (("fetch_kline_df", (bars, "test")), ("fetch_batch_realtime_quotes", {}),
                               ("fetch_capital_flow", None)):
            self.enterContext(patch.object(main.market_data, method, AsyncMock(return_value=result)))
        self.gateway = self.enterContext(patch.object(httpx.AsyncClient, "post", side_effect=self.reply))
        os.environ["QUANTA_RETRY_CITATIONS"] = "0"
        self.enterContext(patch.object(main.web_jobs, "jobs", {}))
        self.enterContext(patch.object(engine, "_LLM_SEMAPHORE", None))
        self.outputs = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(main.web_jobs, "OUTPUTS", self.outputs))
        os.environ.pop("VERCEL", None)
        os.environ["QUANTA_LLM_MAX_CONCURRENCY"] = "2"
        self.mode = "ok"
        self.sign = 1

    def reply(self, url, **kwargs):
        self.assertEqual(url, "https://gateway.invalid/v1/chat/completions")
        req = kwargs["json"]
        self.assertEqual(req["model"], "deepseek-test")
        inputs = json.loads(req["messages"][1]["content"])
        if self.mode == "timeout":
            raise httpx.ReadTimeout("timeout")
        if self.mode == "401":
            return httpx.Response(401, text="test-only")
        if "events" in inputs:
            rows = [dict(id=e["id"], event_type="行业动态",
                         direction="BULLISH" if self.sign > 0 else "BEARISH",
                         polarity_score=self.sign * .6, impact_intensity=.7, half_life_bars=4,
                         confidence=.8) for e in inputs["events"]]
            if self.mode == "partial" and rows[0]["id"] == "E11":
                rows.pop()
            elif self.mode == "duplicate":
                rows[-1] = rows[0]
            elif self.mode == "invalid":
                rows[0]["confidence"] = 2
            result = {"events": rows}
        else:
            self.assertEqual(len(inputs["top_events"]), min(len(self.items)-1, 40))
            self.assertEqual(inputs["u_win"]["S_ext"], self.sign * .6)
            result = dict(bull_round1=["甲 [E1]"], bear_round1=["乙 [E2]"],
                          bull_round2_rebuttal="丙 [E3]", bear_round2_rebuttal="丁 [E4]",
                          judge_summary="模型结论 [E12]", confidence_level="中",
                          invalidation_triggers=["条件1", "条件2"], bull_weight_pct=55,
                          technical_tags=["技术面"], csi_grade="中性", quadrant_code="同向", quadrant_label="示例")
            if self.mode == "structured":
                self.assertIn("evidence_ids", req["messages"][0]["content"])
                for side in ("bull", "bear"):
                    result[side + "_round1"] = [dict(text="模型立论", evidence_ids=["E2", "E4"])]
                    result[side + "_round2_rebuttal"] = dict(text="模型反驳", evidence_ids=["E1"])
                result["judge_summary"] = dict(text="模型裁决", evidence_ids=["E12"])
            if self.mode == "missing_ref" or (self.mode == "repair" and self.gateway.call_count == 3):
                result["bull_round1"].append("未引用的第二项")
            if self.mode == "bad_id":
                result["judge_summary"] = "错误引用 [E13]"
            if self.mode == "missing":
                result.pop("bear_round2_rebuttal")
        body = dict(model="wrong" if self.mode == "wrong" else req["model"],
                    id=f"req-{self.gateway.call_count}", choices=[{"message": {"content":
                    "bad" if self.mode == "bad_json" else json.dumps(result)}}])
        if "events" not in inputs:
            choice = body["choices"][0]
            choice["finish_reason"] = "stop"
            if self.mode == "length":
                choice["finish_reason"] = "length"
                choice["message"]["content"] = '{"bull_round1":'
            if self.mode == "empty":
                choice["message"]["content"] = ""
            if self.mode == "malformed":
                choice["message"]["content"] = "not JSON"
        if self.mode != "unknown":
            body["usage"] = dict(prompt_tokens=11, completion_tokens=9, total_tokens=20)
        return httpx.Response(200, json=body)

    async def analyze(self, path=""):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://test") as client:
            return await client.get("/api/fusion/SZ300750" + path, params={"anchor": "2026-12-18"})

    async def test_complete_and_sensitive_to_scores(self):
        resp = await self.analyze()
        self.assertEqual(resp.status_code, 200, resp.text[:250])
        x = resp.json()
        self.assertEqual(x["llm_meta"]["new_tokens"], 60)
        self.assertEqual(x["off_market"]["count"], 12)
        self.assertTrue(all(e["scored_by"] == "llm:deepseek-test" for e in x["off_market"]["events"]))
        self.assertIn("模型结论 [E12]", x["report_markdown"])
        self.assertEqual(x["fusion"]["quadrant_advice"], x["debate"]["judge"]["summary"])
        self.sign = -1
        y = (await self.analyze()).json()
        self.assertGreater(x["fusion"]["csi"], y["fusion"]["csi"])
        self.assertEqual(self.gateway.call_count, 6)
        self.assertNotIn("test-only", str(self.log.call_args_list))

    async def test_no_cache_on_failure(self):
        self.assertEqual((await self.analyze()).status_code, 200)
        self.mode = "timeout"
        for path in ("", "/report"):
            resp = await self.analyze(path)
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["error_code"], "gateway_network")
            self.assertNotIn("Content-Disposition", resp.headers)
            self.assertNotIn("fusion", resp.json())
        self.assertEqual(self.gateway.call_count, 5)

    async def test_rejected_outputs(self):
        for mode in ("401", "partial", "duplicate", "invalid", "bad_json", "bad_id", "missing", "wrong"):
            with self.subTest(mode=mode):
                self.mode = mode
                resp = await self.analyze()
                self.assertEqual(resp.status_code, 502)
                self.assertNotIn("report_markdown", resp.json())
                self.assertNotIn("test-only", resp.text)

    async def test_full_sample_and_zero_control(self):
        self.items.extend(dict(title=f"宁德时代消息 {i}", published_at="2026-12-16 12:00:00",
                               source_type="news") for i in range(36))
        x = await main.compute_fusion_payload("SZ300750", anchor="2026-12-18", ctrl_lambda=0)
        self.assertEqual(self.gateway.call_count, 5)
        self.assertEqual(x["off_market"]["count"], 40)
        self.assertEqual(x["llm_meta"]["new_tokens"], 100)
        self.assertIn("| E40 |", x["report_markdown"])
        self.assertEqual(x["control_comparison"]["delta"]["delta_p_up_pct"], 0)

    async def test_stage_budgets_and_stop(self):
        x = (await self.analyze()).json()
        self.assertEqual([call.kwargs["json"]["max_tokens"] for call in self.gateway.call_args_list],
                         [4096, 4096, 8192])
        self.assertEqual(x["llm_meta"]["stage_details"][-1]["finish_reason"], "stop")

    async def test_truncated_debate_is_not_retried_or_published(self):
        self.mode = "length"
        resp = await self.analyze("/report")
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.json()["error_code"], "truncated")
        self.assertNotIn("report_markdown", resp.json())
        self.assertEqual(self.gateway.call_count, 3)
        entry = self.log.call_args.args[0]
        self.assertEqual(entry["finish_reason"], "length")
        self.assertEqual(entry["status"], "truncated")
        self.assertEqual(entry["total_tokens"], 20)

    async def test_failure_diagnostics(self):
        for mode, code in (("empty", "empty_content"), ("malformed", "invalid_json"),
                           ("missing", "invalid_output"), ("bad_id", "invalid_output")):
            with self.subTest(mode=mode):
                self.mode = mode
                resp = await self.analyze()
                self.assertEqual(resp.json()["error_code"], code)
                self.assertNotIn("report_markdown", resp.json())
                if mode == "missing":
                    self.assertIn("bear_round2_rebuttal", resp.json()["error"])
                if mode == "bad_id":
                    self.assertIn("引用编号", resp.json()["error"])

    async def test_unknown_usage(self):
        self.mode = "unknown"
        x = (await self.analyze()).json()
        self.assertIsNone(x["llm_meta"]["new_tokens"])
        self.assertIn("未完整返回用量", x["report_markdown"])

    async def test_blocked_inputs(self):
        x = await main.compute_fusion_payload("SZ300750", use_llm=False)
        self.assertEqual(x["error_code"], "llm_required")
        for path in ("", "/report"):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                         base_url="http://test") as client:
                resp = await client.get("/api/fusion/SZ300750" + path + "?use_llm=false")
                self.assertEqual(resp.status_code, 400)
        self.items.clear()
        self.assertEqual((await self.analyze()).json()["error_code"], "no_evidence")
        os.environ["BUPT_API_KEY"] = "<YOUR_BUPT_API_KEY>"
        self.assertEqual((await self.analyze()).json()["error_code"], "missing_key")
        self.gateway.assert_not_called()

    async def test_explicit_ids_render_in_report(self):
        self.mode = "structured"
        x = (await self.analyze()).json()
        self.assertEqual(x["debate"]["bull"]["round1"], ["模型立论[E2][E4]"])
        self.assertIn("模型反驳[E1]", x["report_markdown"])
        self.assertIn("模型裁决[E12]", x["report_markdown"])
        self.assertEqual(self.gateway.call_count, 3)

    def test_citation_formats(self):
        ids = {"E1", "E2"}
        for group in ("[E1,E2]", "【E1、E2】", "（E1，E2）", "［Ｅ１］[e2]", "[E1][E2]"):
            self.assertEqual(engine._evidence_text("论据" + group, ids, "claim"), "论据[E1][E2]")
        for bad in ("无引用", "【E1、E2】", "正文[E1][E3]", "正文[E1,E99]", "正文[E1-E2]",
                    {"text": "观点", "evidence_ids": []}, {"text": "观点", "evidence_ids": ["E3"]},
                    {"text": "观点[E99]", "evidence_ids": ["E1"]}, {"text": "无编号", "evidence_ids": [1]}):
            with self.assertRaises(engine._CitationError):
                engine._evidence_text(bad, ids, "claim")

    async def test_missing_reference_path_and_default_no_retry(self):
        self.mode = "missing_ref"
        r = await self.analyze()
        self.assertEqual(r.status_code, 502)
        self.assertIn("bull_round1[1]", r.json()["error"])
        self.assertNotIn("未引用的第二项", str(self.log.call_args_list))
        self.assertEqual(self.gateway.call_count, 3)

    async def test_opt_in_retry_counts_both_debates(self):
        os.environ["QUANTA_RETRY_CITATIONS"] = "1"
        self.mode = "repair"
        x = (await self.analyze()).json()
        self.assertEqual(self.gateway.call_count, 4)
        rows = x["llm_meta"]["stage_details"]
        self.assertEqual([r["stage"] for r in rows], [engine.STAGES[0]]*2 + [engine.STAGES[1]]*2)
        self.assertEqual([r["status"] for r in rows], ["ok", "ok", "invalid_output", "ok"])
        self.assertEqual(x["llm_meta"]["new_tokens"], 80)
        self.assertNotIn("未引用的第二项", x["report_markdown"])

    async def test_retry_cannot_bypass_validation(self):
        os.environ["QUANTA_RETRY_CITATIONS"] = "1"
        self.mode = "bad_id"
        r = await self.analyze("/report")
        self.assertEqual(r.status_code, 502)
        self.assertEqual(self.gateway.call_count, 4)
        self.assertNotIn("report_markdown", r.json())

    async def web(self, job_id=None, **params):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://test/api/analysis-jobs/") as client:
            if job_id:
                return (await client.get(job_id)).json()
            return (await client.request("POST", "SZ300750", params=params)).json()

    async def finish(self, started):
        await main.web_jobs.jobs[started["id"]].task
        return await self.web(started["id"])

    async def test_web_single_flight_cache_and_refresh(self):
        first = await self.web()
        again = await self.web()
        self.assertEqual(first["id"], again["id"])
        self.assertEqual((await self.finish(first))["state"], "done")
        result = (await self.web())["result"]
        self.assertTrue(result["llm_meta"]["cached"])
        self.assertEqual(result["llm_meta"]["new_tokens"], 0)
        self.assertEqual(result["llm_meta"]["total_tokens"], 60)
        self.assertEqual(self.gateway.call_count, 3)
        self.assertEqual((await self.finish(await self.web(refresh=True)))["state"], "done")
        self.assertEqual(self.gateway.call_count, 6)

    async def test_web_expired_result_cannot_mask_failure(self):
        first = await self.web()
        await self.finish(first)
        main.web_jobs.jobs[first["id"]].finished -= 610
        self.mode = "timeout"
        update = await self.web()
        self.assertTrue(update["preview"]["llm_meta"]["cached"])
        failure = await self.finish(update)
        self.assertEqual(failure["state"], "failed")
        self.assertNotIn("preview", failure)
        self.assertNotIn("result", failure)
        self.assertIn("error", await self.web("missing"))

    async def test_web_parallel_scores_before_debate(self):
        gate = asyncio.Event()
        seen = []
        async def reply(url, **kwargs):
            inputs = json.loads(kwargs["json"]["messages"][1]["content"])
            if "events" in inputs:
                seen.append(inputs["events"][0]["id"])
                if len(seen) == 2:
                    gate.set()
                await asyncio.wait_for(gate.wait(), 2)
            else:
                self.assertEqual(len(seen), 2)
            return self.reply(url, **kwargs)
        self.gateway.side_effect = reply
        r = await self.finish(await self.web())
        self.assertEqual(r["state"], "done")
        self.assertEqual(seen, ["E1", "E11"])
        self.assertEqual(self.gateway.call_count, 3)

    async def test_web_cli_preview_is_labelled_and_isolated(self):
        p = (await self.analyze()).json()
        (self.outputs / "analysis_SZ300750_2026-12-18.md").write_text(p.pop("report_markdown"), encoding="utf-8")
        (self.outputs / "metrics_SZ300750_2026-12-18.json").write_text(json.dumps(p), encoding="utf-8")
        first = await self.web()
        self.assertTrue(first["preview"]["llm_meta"]["cached"])
        self.assertEqual((await self.finish(first))["state"], "done")
        for kwargs in (dict(lookback_days=7), dict(ctrl_lambda=0), dict(anchor="2026-12-18")):
            other = await self.web(**kwargs)
            self.assertIsNone(other["preview"])
            await self.finish(other)
        self.assertIn("error", await self.web(use_llm=False))
        os.environ["BUPT_API_KEY"] = ""
        self.assertIn("error", await self.web())

    async def test_web_timeout_and_invalid_output(self):
        self.mode = "bad_id"
        result = await self.finish(await self.web())
        self.assertEqual(result["state"], "failed")
        self.assertNotIn("result", result)
        with patch.object(main.web_jobs, "JOB_TIMEOUT", 0):
            self.assertEqual((await self.finish(await self.web()))["state"], "failed")
