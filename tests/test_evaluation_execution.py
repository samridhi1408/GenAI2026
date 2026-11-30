"""Offline crash/replay tests. Fixture tasks concern inventory labels only."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from bioloopbench.entrytasks import execution as ex
from bioloopbench.entrytasks.agent import MODES, _run_episode as run_episode
from bioloopbench.entrytasks.judge import score_episode
from bioloopbench.entrytasks.run_state import prepare_run
from bioloopbench.taskgen import llm
from bioloopbench.taskgen.store import write_json


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dataset = Path(temp.name) / "data"
        self.manifest = Path(temp.name) / "ids.json"
        write_json(self.manifest, ["B", "A"])
        models = {"judge": "mock:judge", "gatekeeper": "mock:lab"}
        write_json(self.dataset / "config.json", {"models": models, "workers": 1, "max_cost_usd": None})
        self.protocol = "Inventory notebook. Labels are blue and stored in a cabinet."
        for tid in ("A", "B"):
            public = {"task_id": tid, "split": "test", "budget": 3, "opening": "There is an unreadable label."}
            private = dict(public, status="accepted", pmcid="article", fixes=[{"id": "F1", "fix": "Replace label"}],
                           step_refs=["1"])
            write_json(self.dataset / "public" / (tid + ".json"), public)
            write_json(self.dataset / "private" / (tid + ".json"), private)
        (self.dataset / "protocols").mkdir()
        (self.dataset / "protocols/article.txt").write_text(self.protocol)
        write_json(self.dataset / "facts/A.json", {"historical": "must never appear in prompts"})
        self.calls = []
        self.interrupt = None
        self.error = None
        handlers = {r: self.handler(r) for r in ("solver", "judge", "lab")}
        mock = patch.dict(llm.MockBackend.handlers, handlers, clear=True)
        mock.start()
        self.addCleanup(mock.stop)

    def handler(self, role):
        def answer(system, messages):
            self.calls.append((role, system, deepcopy(messages)))
            if self.interrupt and self.interrupt(role, system, messages):
                raise KeyboardInterrupt()
            if self.error and role == self.error[0]:
                raise self.error[1]
            if role == "lab":
                return json.dumps({"kind": "answer", "answer": messages[-1]["content"].splitlines()[-1]})
            if role == "judge":
                return '{"matches":[{"proposal":"P1","matches":"F1"}]}'
            if "You may ask up to" in messages[0]["content"] and len(messages) <= 5:
                question = {1: "Colour?", 3: "Location?", 5: " colour? "}[len(messages)]
                return json.dumps({"action": {"type": "ask", "question": question}})
            return '{"action":{"type":"answer","fixes":["Replace label"],"step":"1"}}'
        return answer

    def prep(self, modes=MODES):
        return prepare_run(self.dataset, "mock:solver", modes, task_ids=self.manifest)

    def execute(self, root, **kw):
        return ex.execute_run(self.dataset, root, **kw)

    def row(self, root, mode, tid="B"):
        return ex.checked(ex.checkpoint_path(root, mode, tid))

    def test_cache_isolation_replay_and_equivalence(self):
        public = ex.read(self.dataset / "public/B.json")
        private = ex.read(self.dataset / "private/B.json")
        # Exercise the legacy cache through its real writer/reader with a scripted transport.
        calibration = self.dataset / "llm_cache"
        calibrated = '{"action":{"type":"answer","fixes":["Calibration sentinel"]}}'
        def simulated(*args, managed=None):
            if managed:
                managed()
            return llm.MockBackend.call(*args)
        backend = patch.dict(llm._BACKENDS, {"openai": simulated})
        backend.start()
        self.addCleanup(backend.stop)
        with patch.object(llm, "CACHE_DIR", calibration):
            with patch.dict(llm.MockBackend.handlers, {"solver": lambda *_: calibrated}):
                cached = run_episode(public, self.protocol, "openai:solver", "mock:lab", mode="symptom_only")
            self.assertEqual(cached, run_episode(public, self.protocol, "openai:solver", "mock:lab", mode="symptom_only"))
            self.assertEqual(cached["final"]["fixes"], ["Calibration sentinel"])
        def snapshot():
            return {p: p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()}
        before = snapshot()
        expected = {}
        legacy_calls = []
        with tempfile.TemporaryDirectory() as facts:
            for mode in MODES:
                self.calls.clear()
                ep = run_episode(public, self.protocol, "openai:solver", "mock:lab", mode=mode, facts_dir=facts)
                expected[mode] = (ep, score_episode(private, ep, "mock:judge"))
                legacy_calls.extend(self.calls)
        for _ in range(2):
            override = self.dataset.parent / "authorized.json"
            write_json(override, {"spending": {"max_usd": 1, "max_workers": 1, "roles": {
                "agent": {"model": "openai:solver", "basis": "token_rates", "input_usd_per_million": 1,
                          "output_usd_per_million": 1, "pricing_source_sha256": "0" * 64},
                "judge": {"model": "mock:judge"}, "gatekeeper": {"model": "mock:lab"}}}})
            root = prepare_run(self.dataset, "openai:solver", MODES, task_ids=self.manifest, eval_config=override)
            self.calls.clear()
            original_open = Path.open
            def guard(path, *args, **kwargs):
                if path.is_relative_to(calibration) or path.is_relative_to(self.dataset / "facts"):
                    self.fail("Evaluation accessed legacy cache or facts")
                return original_open(path, *args, **kwargs)
            with (patch.object(ex, "check_live"), patch("bioloopbench.entrytasks.spending.check_account"), patch.object(llm, "CACHE_DIR", calibration), patch.object(llm, "chat", side_effect=AssertionError),
                  patch.object(Path, "open", guard)):
                result = self.execute(root)
            self.assertEqual(result["checkpoints"], [f"checkpoints/{m}/{t}.json" for m in MODES for t in ("B", "A")])
            self.assertEqual(len([c for c in self.calls if c[0] == "judge"]), 2)
            self.assertEqual(len([c for c in self.calls if c[0] == "lab"]), 4)
            self.assertFalse(any("historical" in c[1] for c in self.calls))
            for mode in MODES:
                row = self.row(root, mode)
                self.assertEqual((row["episode"], row["score"]), expected[mode])
            self.assertGreater(self.row(root, "symptom_only")["usage"]["hits"], 0)
            self.assertEqual(set(map(repr, legacy_calls)), set(map(repr, self.calls)))
            self.assertTrue((root / "reply_cache").is_dir())
            self.assertEqual(snapshot(), before)

    def test_interrupted_ask_rebuilds_only_prefix(self):
        reference = self.prep(["ask"])
        self.execute(reference)
        expected = self.row(reference, "ask")
        clean_calls = list(self.calls)
        self.calls.clear()
        root = self.prep(["ask"])
        self.interrupt = lambda role, system, msgs: role == "solver" and len(msgs) == 5
        with self.assertRaises(KeyboardInterrupt):
            self.execute(root)
        self.assertEqual(ex.checked(root / "execution.json")["status"], "incomplete")
        self.interrupt = None
        self.execute(root, resume=True)
        row = self.row(root, "ask")
        self.assertEqual((expected["episode"], expected["score"]), (row["episode"], row["score"]))
        # Exactly the interrupted call was repeated; all earlier request contexts were identical.
        self.calls.pop(4)
        self.assertEqual(clean_calls, self.calls)

    def test_judge_interruption_preserves_solver_and_terminal_work(self):
        root = self.prep(["symptom_only"])
        judges = 0
        def interrupt(role, system, messages):
            nonlocal judges
            judges += role == "judge"
            return role == "judge" and judges == 2
        self.interrupt = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.execute(root)
        self.assertEqual(self.row(root, "symptom_only")["outcome"], "completed")
        self.assertEqual(self.row(root, "symptom_only", "A")["outcome"], "awaiting_judge")
        self.calls.clear()
        self.interrupt = None
        self.execute(root, resume=True)
        self.assertEqual([c[0] for c in self.calls], ["judge"])
        with self.assertRaises(ValueError):
            self.execute(root, resume=True)

    def test_budget_and_foreign_or_corrupt_checkpoints(self):
        root = self.prep(["symptom_only"])
        self.error = ("judge", llm.BudgetExceeded())
        with self.assertRaises(llm.BudgetExceeded):
            self.execute(root)
        other = self.prep(["symptom_only"])
        with self.assertRaises(llm.BudgetExceeded):
            self.execute(other)
        self.error = None
        path = ex.checkpoint_path(root, "symptom_only", "B")
        valid = path.read_bytes()
        malformed = ex.checked(path)
        malformed["episode"]["final"] = {"fixes": []}
        ex.put(path, ex.seal(malformed))
        with self.assertRaisesRegex(ValueError, "ranked fixes"):
            self.execute(root, resume=True)
        path.write_bytes(ex.checkpoint_path(other, "symptom_only", "B").read_bytes())
        for bad in (path.read_bytes(), valid.replace(b"awaiting_judge", b"completed")):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.execute(root, resume=True)
        path.write_bytes(valid)
        self.execute(root, resume=True)

    def test_frozen_inputs_and_lock(self):
        root = self.prep()
        with ex.exclusive(root), self.assertRaisesRegex(ValueError, "locked"):
            self.execute(root)
        for path in [self.dataset/"config.json", self.dataset/"protocols/article.txt",
                     root/"cohort.json", root/"run.json"]:
            before = path.read_bytes()
            if path.name == "run.json":
                data = ex.read(path)
                data["evaluation"]["workers"] += 1
                write_json(path, data)
            elif path.name == "cohort.json":
                write_json(path, ["A"])
            else:
                path.write_bytes(before + b" ")
            with self.assertRaises(ValueError):
                self.execute(root)
            path.write_bytes(before)
        self.assertFalse(self.calls)

    def test_provenance_or_endpoint_change_rejected_before_dispatch(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://old.invalid/path"}):
            root = prepare_run(self.dataset, "openai:solver", ["ask"])
            current = ex.code_state()
            for field in ("prompt_sha256", "source_sha256", "commit"):
                with self.subTest(field=field), patch.object(ex, "code_state", return_value={**current, field: None}):
                    with self.assertRaisesRegex(ValueError, "provenance"):
                        self.execute(root)
            with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://new.invalid/path"}):
                with self.assertRaisesRegex(ValueError, "endpoint"):
                    self.execute(root)
        self.assertFalse((root / "execution.json").exists())

    def test_damaged_cache_rejected_before_resume(self):
        root = self.prep(["ask"])
        self.interrupt = lambda role, *_: role == "lab"
        with self.assertRaises(KeyboardInterrupt):
            self.execute(root)
        db = sqlite3.connect(root / "reply_cache/requests.sqlite3")
        with db:
            idx, raw = db.execute("SELECT id,record FROM events LIMIT 1").fetchone()
            db.execute("UPDATE events SET record=? WHERE id=?", (json.dumps({**json.loads(raw), "text": "damaged"}), idx))
        db.close()
        self.calls.clear()
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.execute(root, resume=True)
        self.assertFalse(self.calls)

    def test_cli_and_ordinary_solver_failure(self):
        from contextlib import redirect_stdout
        from io import StringIO
        root = self.prep(["symptom_only"])
        with patch.dict(llm.MockBackend.handlers, {"solver": lambda *_: "malformed"}), redirect_stdout(StringIO()):
            ex.main(["--dataset", str(self.dataset), "--execute", str(root)])
        row = self.row(root, "symptom_only")
        self.assertEqual((row["outcome"], row["failure_stage"], row["error_type"]),
                         ("model_failure", "agent", "LLMError"))
        self.assertEqual(row["usage"]["requests"], 3)
        self.assertEqual(row["episode"]["final"], None)
        self.assertEqual(row["score"]["fixes_recovered"], 0)

    def test_gatekeeper_outage_preserves_observed_round(self):
        self.error = ("lab", OSError("private transport detail"))
        root = self.prep(["ask"])
        self.execute(root)
        row = self.row(root, "ask")
        self.assertEqual((row["outcome"], row["failure_stage"], row["error_type"]),
                         ("infrastructure_failure", "gatekeeper", "OSError"))
        self.assertEqual(row["episode"]["rounds"][0]["action"]["question"], "Colour?")
        self.assertIsNone(row["episode"]["final"])
        self.assertNotIn("private transport detail", json.dumps(row))

    def test_two_workers_keep_manifest_order(self):
        cfg = ex.read(self.dataset / "config.json")
        write_json(self.dataset / "config.json", {**cfg, "workers": 2})
        root = self.prep(["symptom_only"])
        both = threading.Barrier(2, timeout=10)
        def answer(*args):
            both.wait()
            return self.handler("solver")(*args)
        with patch.dict(llm.MockBackend.handlers, {"solver": answer}):
            result = self.execute(root)
        self.assertEqual(result["checkpoints"], ["checkpoints/symptom_only/B.json", "checkpoints/symptom_only/A.json"])

    def test_reported_budget_survives_restart(self):
        cfg = ex.read(self.dataset / "config.json")
        write_json(self.dataset / "config.json", {**cfg, "max_cost_usd": 1})
        root = self.prep(["symptom_only"])
        def priced(*args):
            text, _, _ = llm.MockBackend.call(*args)
            return text, 11, 5, 1.0
        with patch.dict(llm._BACKENDS, {"mock": priced}):
            for resume in (False, True):
                with self.assertRaises(llm.BudgetExceeded):
                    self.execute(root, resume=resume)
                row = self.row(root, "symptom_only")
                self.assertEqual(row["outcome"], "awaiting_judge")
                self.assertEqual((row["usage"]["input_tokens"], row["usage"]["output_tokens"]), (11, 5))
                self.assertEqual(row["usage"]["reported_cost_usd"], 1)
        self.assertEqual([c[0] for c in self.calls], ["solver"])

    def test_abrupt_process_exit_releases_lock(self):
        root = self.prep(["symptom_only"])
        # Exit in the judge call, after the worker has durably saved the solver answer.
        program = """
import os, sys
from bioloopbench.taskgen import llm
from bioloopbench.entrytasks.execution import execute_run
llm.MockBackend.handlers = {
    "solver": lambda *_: '{"action":{"type":"answer","fixes":["Replace label"]}}',
    "judge": lambda *_: os._exit(71)}
execute_run(*sys.argv[1:])
"""
        result = subprocess.run([sys.executable, "-B", "-c", program, str(self.dataset), str(root)], timeout=20)
        self.assertEqual(result.returncode, 71)
        self.assertEqual(ex.checked(root / "execution.json")["status"], "running")
        self.assertEqual(self.row(root, "symptom_only")["outcome"], "awaiting_judge")
        self.execute(root, resume=True)
        self.assertEqual([c[0] for c in self.calls], ["judge", "solver", "judge"])

    def test_concurrent_execution_and_resume_rejected(self):
        root = self.prep(["symptom_only"])
        entered, release = threading.Event(), threading.Event()
        def pause(role, *_):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("timed out waiting for lock test")
        self.interrupt = pause
        with ThreadPoolExecutor(1) as pool:
            owner = pool.submit(self.execute, root)
            try:
                self.assertTrue(entered.wait(10))
                for resume in (False, True):
                    with self.assertRaisesRegex(ValueError, "locked"):
                        self.execute(root, resume=resume)
            finally:
                release.set()
            self.assertEqual(owner.result()["status"], "execution-finished")

    def test_judge_failures_are_terminal(self):
        for exc, outcome in [(llm.Refusal(), "model_failure"), (llm.LLMError(), "infrastructure_failure")]:
            root = self.prep(["symptom_only"])
            self.error = ("judge", exc)
            self.interrupt = lambda role, *_: role == "solver" and ex.checkpoint_path(root,"symptom_only","B").exists()
            with self.assertRaises(KeyboardInterrupt):
                self.execute(root)
            row = self.row(root, "symptom_only")
            self.assertEqual((row["outcome"], row["failure_stage"], row["score"]), (outcome, "judge", None))
            self.assertEqual(row["episode"]["final"]["fixes"], ["Replace label"])
            self.error = self.interrupt = None
            self.execute(root, resume=True)
            self.assertEqual(self.row(root, "symptom_only"), row)

    def test_atomic_replacement(self):
        path = self.dataset.parent / "record.json"
        ex.put(path, {"old": True})
        with patch("bioloopbench.entrytasks.execution_store.os.replace", side_effect=OSError), self.assertRaises(OSError):
            ex.put(path, {"new": True})
        self.assertEqual(ex.read(path), {"old": True})
