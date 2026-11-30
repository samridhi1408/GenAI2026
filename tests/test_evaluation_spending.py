"""Simulated prices and local transports only. All tasks concern inventory labels."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import patch
from urllib.error import HTTPError

from bioloopbench.entrytasks import execution, finalize
from bioloopbench.entrytasks.execution_store import checked, put, read
from bioloopbench.entrytasks.run_state import prepare_run
from bioloopbench.entrytasks.spending import SpendingPaused
from bioloopbench.taskgen import llm


class SpendingTests(unittest.TestCase):
    def setUp(self):
        # Only the transport and deployment approval are simulated in these billing tests.
        isolation = patch.object(execution, "check_live")
        isolation.start()
        self.addCleanup(isolation.stop)
        account = patch("bioloopbench.entrytasks.spending.check_account")
        account.start()
        self.addCleanup(account.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name) / "inventory"
        self.override = Path(tmp.name) / "eval.json"
        for tid in ("A", "B"):
            public = dict(task_id=tid, opening="Inventory item " + tid, budget=1, split="test")
            put(self.dataset / "public" / f"{tid}.json", public)
            put(self.dataset / "private" / f"{tid}.json", dict(public, status="accepted", pmcid="inventory",
                fixes=[{"id": "F1", "fix": "Check label"}], step_refs=[]))
        (self.dataset / "protocols").mkdir()
        (self.dataset / "protocols/inventory.txt").write_text("Inventory notebook")
        self.cfg = {"workers": 1, "max_cost_usd": None, "models": {"judge": "mock:judge", "gatekeeper": "mock:lab"}}
        put(self.dataset / "config.json", self.cfg)
        self.policy = {"max_usd": "1.00", "max_workers": 2, "roles": {"agent": {
            "model": "openai:inventory", "basis": "token_rates", "pricing_source_sha256": "a" * 64,
            "input_usd_per_million": 1, "output_usd_per_million": 2}, "judge": {"model": "mock:judge"}}}
        self.calls = []
        self.response = lambda _: self.reply()
        self.answer = '{"action":{"type":"answer","fixes":["Check label"]}}'
        def open_local(request, **kwargs):
            body = json.loads(request.data)
            self.calls.append(body)
            return io.BytesIO(json.dumps(self.response(body)).encode())
        transport = patch("urllib.request.build_opener")
        self.opener = transport.start()
        self.addCleanup(transport.stop)
        self.opener.return_value.open.side_effect = open_local
        mock = patch.dict(llm.MockBackend.handlers, {"judge": lambda *_: '{"matches":[{"proposal":"P1","matches":"F1"}]}'})
        mock.start()
        self.addCleanup(mock.stop)

    def reply(self, text=None, **usage):
        return {"choices": [{"finish_reason": "stop", "message": {"content": self.answer if text is None else text}}],
                "usage": usage or {"prompt_tokens": 10, "completion_tokens": 2}}

    def prepare(self, policy=True, limit=1, modes=("symptom_only",)):
        put(self.override, {"spending": self.policy} if policy else {})
        model = self.policy["roles"].get("agent", {}).get("model", "openai:inventory")
        return prepare_run(self.dataset, model, modes, limit=limit, eval_config=self.override)

    def run_eval(self, root, resume=False):
        return execution.execute_run(self.dataset, root, resume=resume)

    def test_authorization_validation_and_no_dataset_default(self):
        root = self.prepare(policy=False)
        with self.assertRaisesRegex(ValueError, "spending policy"):
            self.run_eval(root)
        original = deepcopy(self.policy)
        for name, value in (("max_usd", -1), ("max_workers", 0), ("roles", {})):
            self.policy = {**original, name: value}
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.prepare()
        for name, value in (("input_usd_per_million", 0), ("output_usd_per_million", None),
                            ("basis", "reported"), ("pricing_source_sha256", "bad"), ("model", "anthropic:test")):
            self.policy = deepcopy(original)
            self.policy["roles"]["agent"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.prepare()
        self.assertFalse(self.calls)

    def test_zero_authorization_and_later_exhaustion_preserve_completed_work(self):
        self.policy["max_usd"] = 0
        root = self.prepare()
        with self.assertRaises(SpendingPaused):
            self.run_eval(root)
        self.assertFalse(self.calls)
        self.assertEqual(checked(root / "usage.json")["total"]["attempts"], 0)
        self.policy["max_usd"] = "0.04"
        self.response = lambda _: self.reply(prompt_tokens=10, completion_tokens=2, cost="0.015")
        root = self.prepare(limit=2)
        meta = (root / "run.json").read_bytes()
        with self.assertRaises(SpendingPaused):
            self.run_eval(root)
        first = root / "checkpoints/symptom_only/A.json"
        original = first.read_bytes()
        self.assertTrue(checked(first)["score"]["top1"])
        self.assertFalse((first.parent / "B.json").exists())
        self.assertEqual(checked(root / "execution.json")["status"], "incomplete")
        with self.assertRaises(ValueError):
            finalize.finalize_run(root)
        with self.assertRaises(SpendingPaused):
            self.run_eval(root, resume=True)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual((root / "run.json").read_bytes(), meta)

    def test_concurrent_reservations_stop_other_dispatch(self):
        put(self.dataset / "config.json", {**self.cfg, "workers": 2})
        self.policy["max_usd"] = "0.05"
        root = self.prepare(limit=2)
        denied = threading.Event()
        pause = execution.ReplyCache.pause
        def signal(cache, reason):
            denied.set()
            return pause(cache, reason)
        def slow(_):
            self.assertTrue(denied.wait(5))
            return self.reply(prompt_tokens=20, completion_tokens=5, cost=0.001)
        self.response = slow
        with patch.object(execution.ReplyCache, "pause", signal), self.assertRaises(SpendingPaused):
            self.run_eval(root)
        usage = checked(root / "usage.json")["by_role"]["agent"]
        self.assertEqual((len(self.calls), usage["transport_attempts"], usage["accounted_microusd"]), (1, 1, 1000))
        self.assertEqual(usage["unresolved_reservations_microusd"], 0)
        self.run_eval(root, resume=True)
        self.assertEqual(len(self.calls), 2)

    def test_capability_stop_cancels_reserved_but_unsent_request(self):
        put(self.dataset / "config.json", {**self.cfg, "workers": 2})
        root = self.prepare(limit=2)
        waiting, stopped = threading.Event(), threading.Event()
        backend, pause = llm._BACKENDS["openai"], execution.ReplyCache.pause

        def synchronized(name, system, messages, max_tokens, *, managed):
            if "Inventory item B" in messages[0]["content"]:
                waiting.set()
                self.assertTrue(stopped.wait(5))
            else:
                self.assertTrue(waiting.wait(5))
            return backend(name, system, messages, max_tokens, managed=managed)

        def signal(cache, reason):
            if cache.policy_stop:
                stopped.set()
            return pause(cache, reason)

        self.response = lambda _: {**self.reply(), "groundingMetadata": {"source": "fixture"}}
        with (patch.dict(llm._BACKENDS, {"openai": synchronized}), patch.object(execution.ReplyCache, "pause", signal),
              self.assertRaisesRegex(SpendingPaused, "capability")):
            self.run_eval(root)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((root / "checkpoints").exists())
        summary = checked(root / "usage.json")["total"]
        self.assertEqual(summary["unresolved_reservations_microusd"], 0)
        self.assertEqual(summary["transport_attempts"], 1)
        with self.assertRaisesRegex(SpendingPaused, "capability"):
            self.run_eval(root, resume=True)
        self.assertEqual(len(self.calls), 1)

    def test_corrections_reported_and_estimated_cost_and_cached_judge(self):
        self.cfg["models"]["judge"] = "openai:reviewer"
        put(self.dataset / "config.json", self.cfg)
        self.policy["roles"]["judge"] = {**self.policy["roles"]["agent"], "model": "openai:reviewer"}
        def answer(body):
            if body["model"] == "reviewer":
                return self.reply('{"matches":[{"proposal":"P1","matches":"F1"}]}', prompt_tokens=4, completion_tokens=3)
            if len(self.calls) == 1:
                return self.reply("malformed", prompt_tokens=12, completion_tokens=2, cost=0.0002)
            return self.reply(prompt_tokens=10, completion_tokens=2, cost=0.0004)
        self.response = answer
        root = self.prepare(modes=("full_protocol", "symptom_only"))
        original = {p: p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()}
        self.run_eval(root)
        report = checked(root / "usage.json")
        agent, judge = (report["by_role"][r] for r in ("agent", "judge"))
        self.assertEqual((agent["attempts"], agent["correction_attempts"], agent["input_tokens"], agent["output_tokens"]),
                         (3, 1, 32, 6))
        self.assertEqual((agent["reported_usd"], agent["accounted_microusd"]), ("0.0010", 1000))
        self.assertEqual((judge["attempts"], judge["cache_hits"], judge["accounted_microusd"]), (1, 1, 10))
        self.assertIsNone(judge["reported_usd"])
        self.assertEqual(judge["missing_reported_cost"], 1)
        self.assertEqual(report["total"]["accounted_microusd"], 1010)
        self.assertEqual(report["by_mode"]["symptom_only"]["cache_hits"], 1)
        self.assertEqual(report["total"]["logical_invocations"], 4)
        self.assertEqual(report["total"]["transport_attempts"], len(self.calls))
        finalize.finalize_run(root)
        self.assertEqual(read(root / "results/summary.json")["modes"]["symptom_only"]["top1"], 1)
        self.assertEqual({p: p.read_bytes() for p in original}, original)

    def test_missing_reported_cost_or_tokens_pauses_without_resend(self):
        for basis in ("reported", "token_rates"):
            role = self.policy["roles"]["agent"]
            role.update(basis=basis, model="openrouter:inventory")
            self.response = (lambda _: self.reply()) if basis == "reported" else (lambda _: self.reply(prompt_tokens=10))
            root = self.prepare()
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "fixture"}):
                for resume in (False, True):
                    with self.assertRaisesRegex(SpendingPaused, "unresolved|Unresolved"):
                        self.run_eval(root, resume=resume)
            report = checked(root / "usage.json")
            self.assertIsNone(report["remaining_microusd"])
            self.assertEqual(report["total"]["uncertain_attempts"], 1)
            self.assertEqual(report["total"]["missing_output_tokens"], int(basis == "token_rates"))
            self.assertGreater(report["total"]["unresolved_reservations_microusd"], 0)
            self.assertFalse((root / "checkpoints").exists())
        self.assertEqual(len(self.calls), 2)

    def test_network_failure_no_automatic_retry(self):
        def timeout(_):
            raise HTTPError("https://example.invalid", 503, "scripted", {}, None)
        self.response = timeout
        root = self.prepare()
        with patch("time.sleep", side_effect=AssertionError):
            for resume in (False, True):
                with self.assertRaises(SpendingPaused):
                    self.run_eval(root, resume=resume)
        self.assertEqual(len(self.calls), 1)
        self.assertIsInstance(self.opener.call_args.args[0], llm._NoRedirect)
        self.assertEqual(checked(root / "usage.json")["total"]["transport_attempts"], 1)

    def test_process_exit_retains_pending_reservation_and_prevents_resume(self):
        root = self.prepare()
        script = """
import os,sys
from bioloopbench.entrytasks import execution
from bioloopbench.entrytasks import spending
spending.check_account = lambda *_: None
execution.check_live = lambda *_: None  # mocked transport in the child process
from bioloopbench.entrytasks.execution import execute_run
from bioloopbench.taskgen import llm
def crash(*args, managed):
    managed()
    os._exit(71)
llm._BACKENDS['openai'] = crash
execute_run(*sys.argv[1:])
"""
        result = subprocess.run([sys.executable, "-B", "-c", script, str(self.dataset), str(root)], timeout=20)
        self.assertEqual(result.returncode, 71)
        with redirect_stdout(io.StringIO()) as out:
            execution.main(["--usage", str(root)])
        report = json.loads(out.getvalue())
        self.assertEqual(report["total"]["pending_attempts"], 1)
        self.assertIsNone(report["remaining_microusd"])
        with self.assertRaises(SpendingPaused):
            self.run_eval(root, resume=True)
        self.assertFalse(self.calls)
        self.assertEqual(checked(root / "execution.json")["status"], "incomplete")

    def test_known_refusal_and_reservation_overrun(self):
        def explicit_refusal(_):
            reply = self.reply("", prompt_tokens=3, completion_tokens=1, cost=0)
            reply["choices"][0]["message"]["refusal"] = "declined"
            return reply
        self.response = explicit_refusal
        root = self.prepare()
        self.run_eval(root)
        self.assertEqual(checked(root / "usage.json")["by_role"]["agent"]["reported_usd"], "0")
        self.assertEqual(checked(root / "checkpoints/symptom_only/A.json")["outcome"], "model_failure")
        self.response = lambda _: self.reply(prompt_tokens=3, completion_tokens=1, cost=0.1)
        root = self.prepare()
        for resume in (False, True):
            with self.assertRaisesRegex(SpendingPaused, "assumptions"):
                self.run_eval(root, resume=resume)
        self.assertEqual(checked(root / "usage.json")["total"]["accounted_microusd"], 100000)

    def test_gemini_estimate_and_frozen_stop_date_guard(self):
        self.policy["roles"]["agent"]["model"] = "gemini:inventory"
        self.response = lambda _: {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": self.answer}]}}],
            "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 4, "thoughtsTokenCount": 6}}
        root = self.prepare()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fixture", "GEMINI_KEY_STOP_AFTER": "2000-01-01"}):
            with self.assertRaisesRegex(ValueError, "stop date"):
                self.run_eval(root)
        self.assertFalse(self.calls)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fixture", "GEMINI_KEY_STOP_AFTER": "2099-12-31"}):
            self.run_eval(root)
        group = checked(root / "usage.json")["by_role"]["agent"]
        self.assertEqual((group["output_tokens"], group["accounted_microusd"], group["reported_usd"]), (10, 50, None))

    def test_absent_accounting_database_never_recreates_authorization(self):
        root = self.prepare()
        self.response = lambda _: self.reply(completion_tokens=2)
        with self.assertRaises(SpendingPaused):
            self.run_eval(root)
        path = root / "reply_cache/requests.sqlite3"
        path.rename(path.with_suffix(".saved"))
        with self.assertRaisesRegex(ValueError, "durable usage ledger"):
            self.run_eval(root, resume=True)
        self.assertFalse(path.exists())
        self.assertEqual(len(self.calls), 1)

    def test_genuine_older_database_cannot_restore_spending_authorization(self):
        import shutil
        import sqlite3
        self.policy["max_usd"] = "0.035"
        self.policy["roles"]["agent"]["output_usd_per_million"] = "1.4"
        self.response = lambda _: self.reply(prompt_tokens=20, completion_tokens=6, cost="0.020")
        root = self.prepare(limit=2)
        backup = self.dataset.parent / "older.sqlite"
        request = execution.ReplyCache.request
        def capture(cache, *args, **kw):
            if not backup.exists():
                db = sqlite3.connect(backup)
                try:
                    cache.db.backup(db)
                finally:
                    db.close()
            return request(cache, *args, **kw)
        with patch.object(execution.ReplyCache, "request", capture), self.assertRaises(SpendingPaused):
            self.run_eval(root)
        usage = (root / "usage.json").read_bytes()
        first = (root / "checkpoints/symptom_only/A.json").read_bytes()
        shutil.copyfile(backup, root / "reply_cache/requests.sqlite3")
        with self.assertRaisesRegex(ValueError, "ledger progress"):
            self.run_eval(root, resume=True)
        self.assertEqual((root / "usage.json").read_bytes(), usage)
        self.assertEqual((root / "checkpoints/symptom_only/A.json").read_bytes(), first)
        self.assertEqual(len(self.calls), 1)

    def test_finalization_requires_reconciled_financial_evidence(self):
        from bioloopbench.entrytasks.execution_store import seal
        root = self.prepare()
        self.run_eval(root)
        path = root / "checkpoints/symptom_only/A.json"
        original = path.read_bytes()
        cp = checked(path)
        cp["usage"]["requests"] += 1
        put(path, seal(cp))
        with self.assertRaisesRegex(ValueError, "checkpoint usage"):
            finalize.finalize_run(root)
        path.write_bytes(original)
        path = root / "usage.json"
        summary = checked(path)
        summary["total"]["accounted_microusd"] += 1
        put(path, seal(summary))
        with self.assertRaisesRegex(ValueError, "spending evidence"):
            finalize.finalize_run(root)
        self.assertFalse((root / "results").exists())

    def test_disconnect_partial_answer_errors_and_unsupported_capabilities(self):
        import sqlite3
        variants = [
            {"choice": {"error": {"code": 502}, "finish_reason": "error"}},
            {"top": {"error": {"code": 503}}},
            {"choice": {"finish_reason": "length"}}, {"choice": {"finish_reason": None}},
            {"message": {"content": ""}}, {"message": {"tool_calls": [{"id": "tool"}]}},
            {"message": {"annotations": [{"type": "url_citation"}]}},
            {"usage": {"server_tool_use": {"web_search_requests": 1}}},
            {"top": {"groundingMetadata": {"web": "fixture"}}},
        ]
        self.policy["roles"]["agent"]["model"] = "openrouter:inventory"
        for index, variant in enumerate(variants):
            def response(_):
                data = self.reply(prompt_tokens=9, completion_tokens=4, cost="0.001")
                data.update(model="served-snapshot", provider="fixture-route", id="receipt-one", **variant.get("top", {}))
                data["choices"][0].update(variant.get("choice", {}))
                data["choices"][0]["message"].update(variant.get("message", {}))
                data["usage"].update(variant.get("usage", {}))
                return data
            self.response = response
            root = self.prepare()
            with self.subTest(variant=variant), patch.dict(os.environ, {"OPENROUTER_API_KEY":"fixture"}):
                if index >= 5:
                    with self.assertRaisesRegex(SpendingPaused, "capability"):
                        self.run_eval(root)
                    self.assertFalse((root / "checkpoints").exists())
                    self.assertEqual(checked(root / "usage.json")["total"]["accounted_microusd"], 1000)
                    continue
                self.run_eval(root)
                finalize.finalize_run(root)
                row = read(root / "results/symptom_only.json")[0]
                self.assertEqual((row["outcome"], row["failure_stage"], row["score"]),
                                 ("infrastructure_failure", "agent", None))
                self.assertEqual(checked(root/"usage.json")["total"]["accounted_microusd"], 1000)
                db = sqlite3.connect(root / "reply_cache/requests.sqlite3")
                try:
                    receipt = json.loads(db.execute("SELECT record FROM events").fetchone()[0])
                finally:
                    db.close()
                self.assertEqual(receipt["provider_observation"], {"served_model":"served-snapshot",
                                 "route":"fixture-route", "receipt_id":"receipt-one"})
                self.assertIsNone(receipt["text"])

    def test_chat_usage_contradictions_remain_unresolved_on_resume(self):
        base = {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26}
        for invalid in ({"total_tokens": 900, "completion_tokens_details": {"reasoning_tokens": 800}},
                        {"total_tokens": 27}, {"total_tokens": True},
                        {"completion_tokens_details": {"reasoning_tokens": 7}},
                        {"completion_tokens_details": {"reasoning_tokens": -1}},
                        {"completion_tokens_details": {"reasoning_tokens": False}},
                        {"prompt_tokens_details": {"cached_tokens": 21}},
                        {"prompt_tokens": 20.5}, {"reasoning_tokens": 800}, {"completion_tokens": -1}):
            with self.subTest(invalid=invalid):
                self.response = lambda _: self.reply(**{**base, **invalid, "cost": "0.001"})
                root = self.prepare(limit=2)
                before = len(self.calls)
                for resume in (False, True):
                    with self.assertRaises(SpendingPaused):
                        self.run_eval(root, resume=resume)
                    self.assertEqual(len(self.calls), before + 1)
                    summary = checked(root / "usage.json")
                    self.assertIsNone(summary["remaining_microusd"])
                    self.assertEqual(summary["total"]["uncertain_attempts"], 1)
                    self.assertEqual(summary["total"]["reported_usd"], "0.001")
                    self.assertFalse((root / "checkpoints").exists())
        self.response = lambda _: self.reply(**base, completion_tokens_details={"reasoning_tokens": 4})
        root = self.prepare()
        self.run_eval(root)
        self.assertEqual(checked(root / "usage.json")["by_role"]["agent"]["accounted_microusd"], 32)

    def test_gemini_invalid_components_totals_and_grounding(self):
        self.policy["roles"]["agent"]["model"] = "gemini:inventory"
        valid = {"promptTokenCount":30, "candidatesTokenCount":4, "thoughtsTokenCount":2, "totalTokenCount":36}
        with patch.dict(os.environ, {"GEMINI_API_KEY":"fixture", "GEMINI_KEY_STOP_AFTER":"2099-01-01"}):
            for changes in ({"thoughtsTokenCount":-2,"totalTokenCount":34}, {"totalTokenCount":35},
                            {"cachedContentTokenCount":31}, {"candidatesTokenCount":True},
                            {"promptTokensDetails":[{"tokenCount":-1}]}):
                self.response = lambda _: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":self.answer}]}}],
                                           "usageMetadata":{**valid,**changes}}
                root = self.prepare()
                with self.subTest(changes=changes), self.assertRaises(SpendingPaused):
                    self.run_eval(root)
                self.assertIsNone(checked(root/"usage.json")["remaining_microusd"])
                self.assertFalse((root/"checkpoints").exists())
            for changes in ({"finishReason":"MAX_TOKENS"}, {"groundingMetadata":{"searchEntryPoint":{}}},
                            {"content":{"parts":[{"functionCall":{"name":"search"}}]}}):
                self.response = lambda _: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":self.answer}]},
                                                          **changes}], "usageMetadata":valid}
                root = self.prepare()
                if changes.get("finishReason") == "MAX_TOKENS":
                    self.run_eval(root)
                    self.assertEqual(checked(root/"checkpoints/symptom_only/A.json")["outcome"], "infrastructure_failure")
                else:
                    with self.assertRaisesRegex(SpendingPaused, "capability"):
                        self.run_eval(root)
                    self.assertFalse((root / "checkpoints").exists())
                self.assertEqual(checked(root/"usage.json")["total"]["accounted_microusd"], 42)
