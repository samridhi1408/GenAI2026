"""The unreviewed evaluation pathway, with a temporary dataset and scripted replies."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bioloopbench.entrytasks import evaluate as evaluator
from bioloopbench.entrytasks.agent import MODES
from bioloopbench.taskgen import llm
from bioloopbench.taskgen.store import read_json, write_json


def scripted(model, system, messages, max_tokens):
    """Stands in for every provider: answers by the role named in the model id."""
    if "judge" in model:
        text = {"matches": [{"proposal": "P1", "matches": "F1"}]}
    elif "lab" in model:
        text = {"kind": "answer", "answer": "The label was handwritten."}
    elif len(messages) == 1 and "You may ask" in messages[0]["content"]:
        text = {"action": {"type": "ask", "question": "How was the label made?"}}
    else:
        text = {"action": {"type": "answer", "fixes": ["Replace the label."], "step": "1"}}
    return json.dumps(text), 10, 5, 0.01


class UnreviewedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dataset = self.root / "dataset"
        write_json(self.dataset / "config.json", {"models": {"gatekeeper": "gemini:old", "judge": "gemini:old"},
                                                  "workers": 2, "max_cost_usd": None})
        for tid, split in (("A", "test"), ("B", "development"), ("C", "test")):
            public = dict(task_id=tid, opening="The sample label was unreadable.", split=split, budget=2)
            private = dict(public, pmcid="PMC1" if split == "test" else "PMC2", status="accepted", step_refs=["1"],
                           symptom_solved=tid == "C", fixes=[{"id": "F1", "fix": "Replace label."}])
            write_json(self.dataset / "public" / f"{tid}.json", public)
            write_json(self.dataset / "private" / f"{tid}.json", private)
        (self.dataset / "protocols").mkdir()
        (self.dataset / "protocols/PMC1.txt").write_text("1. Record the label.")
        (self.dataset / "protocols/PMC2.txt").write_text("Development notebook.")
        for name, value in (("CACHE_DIR", None), ("MAX_COST_USD", None), ("USAGE", {})):
            patcher = patch.object(llm, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.dict(llm._BACKENDS, {"openrouter": scripted, "openai": scripted})
        patcher.start()
        self.addCleanup(patcher.stop)

    def cli(self, *argv):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                evaluator.main(["--run", str(self.dataset), *argv])
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def live(self, *extra):
        return self.cli("--unreviewed", "--model", "openrouter:vendor/solver", "--judge", "openrouter:vendor/judge",
                        "--gatekeeper", "openai:lab", "--max-cost-usd", "5", *extra)

    def test_runs_all_modes_with_real_providers_and_labels_results(self):
        code, _, err = self.live()
        self.assertEqual(code, 0, err)
        self.assertIn("UNREVIEWED", err)
        out = self.root / "dataset-evaluations/unreviewed/openrouter_vendor_solver"
        summary = read_json(out / "summary.json")
        self.assertIs(summary["unreviewed"], True)
        self.assertEqual((summary["n_tasks"], summary["split"]), (2, "test"))
        self.assertEqual(read_json(out / "cohort.json"), ["A", "C"])
        for mode in MODES:
            self.assertEqual(summary["modes"][mode]["top1"], 1.0)
            self.assertEqual(summary["modes"][mode]["n_excluding_symptom_solved"], 1)
            self.assertEqual(len(read_json(out / f"{mode}.json")), 2)
        self.assertEqual(summary["modes"]["ask"]["mean_questions_asked"], 1)
        self.assertEqual(summary["modes"]["full_protocol"]["step_accuracy"], 1.0)
        # Nothing is written into the dataset.
        self.assertEqual({p.name for p in self.dataset.iterdir()}, {"config.json", "public", "private", "protocols"})

    def test_repeat_is_served_from_the_cache(self):
        self.assertEqual(self.live()[0], 0)
        first = sum(u["calls"] for u in llm.USAGE.values())
        llm.USAGE.clear()
        self.assertEqual(self.live()[0], 0)
        self.assertGreater(first, 0)
        self.assertEqual(sum(u["calls"] for u in llm.USAGE.values()), 0)

    def test_task_id_manifest_selects_and_orders_the_cohort(self):
        manifest = self.root / "ids.json"
        write_json(manifest, ["C", "A"])
        self.assertEqual(self.live("--task-ids", str(manifest), "--modes", "symptom_only")[0], 0)
        out = self.root / "dataset-evaluations/unreviewed/openrouter_vendor_solver"
        self.assertEqual([r["episode"]["task_id"] for r in read_json(out / "symptom_only.json")], ["C", "A"])

    def test_spending_limit_stops_the_run(self):
        code, _, err = self.live("--max-cost-usd", "0.015")
        self.assertNotEqual(code, 0)
        self.assertIn("limit", err)

    def test_guards(self):
        cases = [
            # Real models are still refused without the explicit flag.
            (("--model", "openrouter:vendor/solver"), "unreviewed"),
            (("--model", "mock:solver", "--judge", "mock:judge"), "require --unreviewed"),
            (("--unreviewed", "--model", "openrouter:vendor/solver"), "max-cost-usd"),
            (("--unreviewed", "--prepare-only", "--model", "mock:solver"), "choose one"),
            # The dataset config names Gemini models, whose key is past its stop date.
            (("--unreviewed", "--model", "openrouter:vendor/solver", "--max-cost-usd", "5"), "stop date"),
            (("--unreviewed", "--model", "openrouter:vendor/solver", "--judge", "openrouter:vendor/judge",
              "--gatekeeper", "openai:lab", "--max-cost-usd", "5", "--output-root", str(self.dataset / "inside")),
             "outside the dataset"),
        ]
        with patch.dict("os.environ", {"GEMINI_KEY_STOP_AFTER": "2000-01-01"}):
            for argv, message in cases:
                with self.subTest(argv=argv):
                    code, _, err = self.cli(*argv)
                    self.assertNotEqual(code, 0)
                    self.assertIn(message, err)


if __name__ == "__main__":
    unittest.main()
