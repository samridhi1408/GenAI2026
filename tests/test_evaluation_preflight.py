"""Entry-task infrastructure tests use temporary datasets and local scripted replies."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bioloopbench.entrytasks import evaluate as evaluator
from bioloopbench.entrytasks.agent import MODES, run_episode
from bioloopbench.entrytasks.judge import score_episode
from bioloopbench.entrytasks.preflight import prepare
from bioloopbench.entrytasks.run_state import configuration, prepare_run
from bioloopbench.taskgen import llm
from bioloopbench.taskgen.store import write_json


class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "dataset"
        self.manifest = self.root / "ids.json"
        self.cfg = {"models": {"gatekeeper": "mock:lab", "judge": "mock:judge"},
                    "workers": 1, "max_cost_usd": None}
        write_json(self.dataset / "config.json", self.cfg)
        for tid, split in (("B", "development"), ("C", "test"), ("A", "test")):
            public = dict(task_id=tid, opening="The sample label was unreadable.", split=split, budget=2)
            private = dict(public, pmcid="PMC2" if split == "development" else "PMC1", status="accepted", step_refs=["1"],
                           fixes=[{"id": "F1", "fix": "Replace label."}])
            write_json(self.dataset / "public" / f"{tid}.json", public)
            write_json(self.dataset / "private" / f"{tid}.json", private)
        protocol = self.dataset / "protocols/PMC1.txt"
        protocol.parent.mkdir()
        protocol.write_text("1. Record the label.")
        protocol.with_name("PMC2.txt").write_text("Development notebook.")
        write_json(self.dataset / "llm_cache/sentinel.json", {"value": "generation only"})

    def submit(self, **options):
        return prepare_run(self.dataset, "mock:solver", MODES, **options)

    def test_selection(self):
        self.assertEqual(prepare(self.dataset).ids, ["A", "C"])
        self.assertEqual(prepare(self.dataset, limit=1).ids, ["A"])
        write_json(self.manifest, ["C", "A"])
        self.assertEqual(prepare(self.dataset, task_ids=self.manifest).ids, ["C", "A"])
        write_json(self.manifest, ["B"])
        self.assertEqual(prepare(self.dataset, task_ids=self.manifest).split, "development")
        write_json(self.manifest, ["B", "C"])
        self.assertEqual(prepare(self.dataset, "all", task_ids=self.manifest).ids, ["B", "C"])

    def test_invalid_cohorts(self):
        for ids, split, limit in (([], None, None), (["A", "A"], None, None),
                                  (["unknown"], None, None), (["B", "A"], None, None),
                                  (["B"], "test", None), (["A"], None, 1),
                                  (None, None, -1), (None, None, 0), ("A", None, None)):
            with self.subTest(ids=ids, split=split, limit=limit):
                write_json(self.manifest, ids)
                with self.assertRaises(ValueError):
                    prepare(self.dataset, split, limit, self.manifest if ids is not None else None)

    def test_corrupt_records_fail_before_dispatch_or_allocation(self):
        mutations = [
            ("public/A.json", None), ("private/A.json", None), ("protocols/PMC1.txt", None),
            ("public/A.json", {"task_id": "B"}), ("public/A.json", {"opening": "different"}),
            ("public/A.json", {"fixes": []}), ("public/A.json", {"budget": True}),
            ("private/A.json", {"pmcid": "../unsafe"}), ("private/A.json", {"fixes": []}),
            ("private/A.json", {"status": "rejected"}), ("private/A.json", {"step_refs": "1"}),
            ("private/A.json", {"symptom_solved": 1})]
        with patch.object(evaluator, "run_episode") as dispatch:
            for name, change in mutations:
                path = self.dataset / name
                before = path.read_bytes()
                with self.subTest(name=name, change=change):
                    if change is None:
                        path.unlink()
                    else:
                        write_json(path, {**json.loads(before), **change})
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        self.submit()
                    path.write_bytes(before)
            dispatch.assert_not_called()
        self.assertFalse((self.root / "dataset-evaluations").exists())

    def test_frozen_metadata_and_cli(self):
        write_json(self.manifest, ["C", "A"])
        override = self.root / "override.json"
        write_json(override, {"model_revisions": {"agent": "openai:model-2026-01-01"}})
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://user:SECRET@host/SECRET?q=SECRET",
                                     "OPENAI_API_KEY": "SECRET"}), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            evaluator.main(["--run", str(self.dataset), "--model", "openai:model", "--prepare-only",
                            "--task-ids", str(self.manifest), "--eval-config", str(override)])
        out, = (self.root / "dataset-evaluations").iterdir()
        raw = (out / "run.json").read_text()
        meta = json.loads(raw)
        self.assertNotIn("SECRET", raw)
        self.assertEqual(json.loads((out / "cohort.json").read_text()), ["C", "A"])
        self.assertEqual(meta["selection"]["manifest_sha256"], sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(meta["evaluation"]["models"]["agent"]["effective"], "openai:model-2026-01-01")
        self.assertIsNone(meta["evaluation"]["models"]["judge"]["resolved_revision"])
        self.assertEqual(meta["input_file_sha256"]["config.json"],
                         sha256((self.dataset / "config.json").read_bytes()).hexdigest())
        self.assertTrue(meta["warnings"])
        self.assertIsInstance(meta["code"]["dirty"], bool)
        self.assertEqual(len(meta["code"]["commit"]), 40)
        self.assertEqual(meta["code"]["prompt_sha256"], sha256(Path(evaluator.__file__).with_name("prompts.py").read_bytes()).hexdigest())
        self.assertFalse((out / "summary.json").exists())

    def test_unique_runs_and_fingerprints(self):
        def capture():
            out = self.submit(output_root=self.root / "outputs")
            return json.loads((out / "run.json").read_text())
        first, second = capture(), capture()
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["dataset_inputs_sha256"], second["dataset_inputs_sha256"])
        (self.dataset / "protocols/PMC1.txt").write_text("Updated fixture")
        self.assertNotEqual(first["dataset_inputs_sha256"], capture()["dataset_inputs_sha256"])

    def test_clean_gate_and_unsafe_directories(self):
        with patch("bioloopbench.entrytasks.run_state.code_state", return_value={"dirty": True}):
            with self.assertRaisesRegex(ValueError, "clean"):
                self.submit(require_clean=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.submit(output_root=self.dataset / "nested")
        link = self.root / "output-link"
        link.symlink_to(self.dataset, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.submit(output_root=link)

    def test_collision_preserves_existing_run(self):
        with patch("bioloopbench.entrytasks.run_state.uuid4") as identifier, \
                patch("bioloopbench.entrytasks.run_state.datetime") as clock:
            identifier.return_value.hex = "fixed"
            clock.now.return_value.strftime.return_value = "fixed-time"
            clock.now.return_value.isoformat.return_value = "fixed-time"
            path = self.submit() / "run.json"
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                self.submit()
            self.assertEqual(original, path.read_bytes())

    def test_preparation_never_dispatches_or_uses_runtime_state(self):
        write_json(self.dataset / "facts/A.json", {"sentinel": "existing facts"})
        write_json(self.manifest, ["C", "B"])
        def snapshot():
            return {p: p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()}
        before = snapshot()
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path.parent.name in ("facts", "llm_cache"):
                self.fail(f"Preparation accessed runtime state: {path}")
            return original_open(path, *args, **kwargs)

        with (patch.object(evaluator, "evaluate", side_effect=AssertionError("executor called")),
              patch.object(llm, "chat", side_effect=AssertionError("model called")),
              patch.object(Path, "open", guarded_open), redirect_stdout(StringIO()) as output):
            evaluator.main(["--run", str(self.dataset), "--model", "mock:solver", "--prepare-only",
                            "--task-ids", str(self.manifest), "--split", "all"])
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "prepared")
        out = Path(result["directory"])
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["cohort.json", "run.json"])
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "prepared")
        self.assertEqual(json.loads((out / "cohort.json").read_text()), ["C", "B"])
        self.assertEqual(snapshot(), before)

    def test_preparation_options_cannot_fall_through_to_execution(self):
        for option in (["--task-ids", str(self.manifest)], ["--output-root", str(self.root)],
                       ["--eval-config", "overrides.json"], ["--require-clean"], ["--legacy-state", "unused"]):
            with (self.subTest(option=option), redirect_stderr(StringIO()), self.assertRaises(SystemExit),
                  patch.object(evaluator, "evaluate", side_effect=AssertionError("executor called"))):
                evaluator.main(["--run", str(self.dataset), "--model", "mock:solver", *option])
        self.assertFalse((self.root / "dataset-evaluations").exists())

    def test_invalid_configuration(self):
        for overrides in ({"workers": 0}, {"max_cost_usd": -1}, {"api_key": "secret"},
                          {"models": {"judge": "unknown:model"}},
                          {"model_revisions": {"agent": "openai:wrong-provider"}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                configuration("mock:solver", MODES, self.cfg, overrides)
        with self.assertRaises(ValueError):
            configuration("mock:solver", ["ask", "ask"], self.cfg, {})

    def test_original_prompts_and_scores_across_modes(self):
        calls = []
        def handler(role):
            def reply(system, messages):
                calls.append((role, system, deepcopy(messages)))
                if role == "judge":
                    return json.dumps({"matches": [{"proposal": "P1", "matches": "F1"}]})
                if role == "lab":
                    return json.dumps({"kind": "answer", "answer": "One label."})
                if "You may ask up to" in messages[0]["content"] and len(messages) == 1:
                    return json.dumps({"action": {"type": "ask", "question": "How many labels?"}})
                return json.dumps({"action": {"type": "answer", "fixes": ["Replace label."], "step": "1"}})
            return reply
        public = json.loads((self.dataset / "public/A.json").read_text())
        private = json.loads((self.dataset / "private/A.json").read_text())
        protocol = (self.dataset / "protocols/PMC1.txt").read_text()
        expected = {}
        with patch.dict(llm.MockBackend.handlers, {r: handler(r) for r in ("solver", "judge", "lab")}):
            for mode in MODES:
                episode = run_episode(public, protocol, "mock:solver", "mock:lab", mode=mode)
                expected[mode] = score_episode(private, episode, "mock:judge")
            original_requests = calls.copy()
            calls.clear()
            with (patch.object(llm, "CACHE_DIR"), patch.object(llm, "MAX_COST_USD", None),
                  redirect_stdout(StringIO()) as output, redirect_stderr(StringIO())):
                evaluator.main(["--run", str(self.dataset), "--model", "mock:solver", "--limit", "1"])
            self.assertEqual(json.loads(output.getvalue())["split"], "test")
        self.assertEqual(original_requests, calls)
        out = self.dataset / "results/mock_solver"
        for mode in MODES:
            self.assertEqual(json.loads((out / f"{mode}.json").read_text())[0]["score"], expected[mode])

    def test_git_ignores_evaluation_artifacts(self):
        names = ["local/site/corpus/xml/demo.xml", "local/site/public/PMC1_e2.json", "elsewhere/evaluation-run-example/run.json", "local/facts/task.json",
                 "entry5k_full.tar.gz", ".env.local", "work/credentials.json", "gen/llm_cache/a.json",
                 "work/checkpoints/task.json", "sample/private/task.json", "work/ask_transcripts.md"]
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(subprocess.run(["git", "check-ignore", "-q", name],
                                 cwd=Path(evaluator.__file__).resolve().parents[2]).returncode, 0)
