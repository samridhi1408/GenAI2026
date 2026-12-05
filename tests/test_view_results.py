import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

spec = importlib.util.spec_from_file_location("view_results", Path(__file__).parent.parent / "scripts" / "view_results.py")
view = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view)


def row(tid, mode, fixes=None, matches=None, rounds=None):
    if fixes is None:
        return {"episode": {"task_id": tid, "status": "error", "error": "LLMError"},
                "score": {"top1": False, "top3": False, "questions_asked": 0, "step_correct": None}}
    hits = [i for i, m in enumerate(matches, 1) if m != "none"]
    return {"episode": {"task_id": tid, "mode": mode, "status": "final", "rounds": rounds or [],
                        "final": {"fixes": fixes, "step": "3"}},
            "score": {"matches": matches, "first_match_rank": hits[0] if hits else None, "top1": hits[:1] == [1],
                      "top3": bool(hits) and hits[0] <= 3, "step_correct": True}}


def package(root):
    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    mode = {"n": 2, "completed": 1, "top1": 0.5, "top3": 0.5, "top1_excluding_symptom_solved": 0.0, "step_accuracy": 1.0}
    put(root / "runs/main/a/summary.json", {"model": "openrouter:lab/alpha", "modes": {"symptom_only": mode}})
    put(root / "runs/main/a/symptom_only.json", [row("T1_e1", "symptom_only", ["<b>swap</b> buffer", "wait"], ["none", "f1"]),
                                                 row("T2_e1", "symptom_only")])
    ask = [{"reasoning": "why", "action": {"type": "ask", "question": "pH?"},
            "result": {"kind": "answer", "answer": "7.4", "consumed": True}}]
    put(root / "runs/ask-strict/a/summary.json", {"model": "openrouter:lab/alpha", "modes": {"ask": {**mode, "mean_questions_asked": 1}}})
    put(root / "runs/ask-strict/a/ask.json", [row("T1_e1", "ask", ["swap buffer"], ["f1"], ask)])
    put(root / "runs/ask-strict/a/ask_diagnosis.json", {"T1_e1": {"label": "blocked"}})
    put(root / "analysis/error_labels.json", [{"model": "openrouter:lab/alpha", "mode": "symptom_only", "task_id": "T2_e1", "label": "generic"}])
    for tid in ("T1_e1", "T2_e1"):
        put(root / f"tasks/{tid}.json", {"task_id": tid, "opening": "Bands are faint.", "technique": "western", "step_refs": ["3"],
                                         "sampled_for_topic": "western", "symptom_solved": False, "budget": 6,
                                         "fixes": [{"id": "f1", "fix": "Change the buffer", "cause": "old buffer"}],
                                         "protocol_view": "Step 1. Mix."})


class ViewResults(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        package(Path(self.tmp.name))
        self.data = view.Data(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pages(self):
        index = view.render(self.data, "/")
        self.assertIn("alpha", index)
        self.assertIn("50.0", index)
        tasks = view.render(self.data, "/tasks?run=main&mode=symptom_only")
        self.assertIn("T1_e1", tasks)
        self.assertIn("class='c top3'>2", tasks)
        self.assertIn("class='c err'>err", tasks)
        self.assertNotIn("T1_e1", view.render(self.data, "/tasks?run=main&mode=symptom_only&show=none"))
        task = view.render(self.data, "/task/T1_e1")
        self.assertIn("&lt;b&gt;swap&lt;/b&gt;", task)   # model text is escaped
        self.assertIn("judge: f1", task)
        self.assertIn("pH?", task)
        self.assertIn("ask diagnosis: label: blocked", task)
        self.assertIn("miss type: generic", view.render(self.data, "/task/T2_e1"))
        self.assertIsNone(view.render(self.data, "/task/missing"))
        self.assertIsNone(view.render(self.data, "/task/..%2Fx"))
        self.assertIsNone(view.render(self.data, "/nope"))

    def test_terminal(self):
        out = io.StringIO()
        with redirect_stdout(out):
            view.print_summary(self.data)
            view.print_task(self.data, "T1_e1")
        self.assertIn("alpha", out.getvalue())
        self.assertIn("A (answered): 7.4", out.getvalue())


if __name__ == "__main__":
    unittest.main()
