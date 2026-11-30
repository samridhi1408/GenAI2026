"""Offline publication and reviewer verification using inventory-label fixtures."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bioloopbench.entrytasks import execution, finalize, transcripts
from bioloopbench.entrytasks.agent import MODES
from bioloopbench.entrytasks.execution_store import checked, exclusive, put, read, seal
from bioloopbench.entrytasks.run_state import prepare_run
from bioloopbench.taskgen import llm


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


class FinalizationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name) / "inventory"
        self.ids = ["J", "G", "S", "H"]
        self.ids_file = Path(tmp.name) / "ids.json"
        put(self.ids_file, self.ids)
        for tid in self.ids:
            public = {"task_id": tid, "opening": "Inventory " + tid, "split": "test", "budget": 1}
            put(self.dataset / "public" / f"{tid}.json", public)
            private = dict(public, status="accepted", pmcid="item", symptom_solved=tid == "H",
                           fixes=[{"id": "F1", "fix": "Reference label."}], step_refs=["1"])
            put(self.dataset / "private" / f"{tid}.json", private)
        (self.dataset / "protocols").mkdir()
        (self.dataset / "protocols/item.txt").write_text("1. Check the inventory label.")
        put(self.dataset / "config.json", {"workers": 2, "max_cost_usd": None,
            "models": {"judge": "mock:judge", "gatekeeper": "mock:lab"}})
        put(self.dataset / "llm_cache/sentinel.json", {"generation": True})
        self.calls = []
        mock = patch.dict(llm.MockBackend.handlers, {r: self.handler(r) for r in ("solver", "judge", "lab")}, clear=True)
        mock.start()
        self.addCleanup(mock.stop)

    def handler(self, role):
        def answer(system, messages):
            self.calls.append(role)
            prompt = messages[0]["content"]
            if role == "judge":
                if "Inventory J" in prompt:
                    raise llm.Refusal("scripted judge refusal")
                return '{"matches":[{"proposal":"P1","matches":"F1"}]}'
            if role == "lab":
                if "Inventory G" in system:
                    raise OSError("scripted outage")
                return '{"kind":"answer","answer":"Blue label."}'
            if "Inventory S" in prompt:
                return "invalid"
            if "You may ask" in prompt and len(messages) == 1:
                return '{"action":{"type":"ask","question":"Label colour?"}}'
            return '{"action":{"type":"answer","fixes":["Replace label."],"step":"1"}}'
        return answer

    def run_fixture(self, modes=MODES):
        root = prepare_run(self.dataset, "mock:solver", modes, task_ids=self.ids_file)
        execution.execute_run(self.dataset, root)
        return root

    def test_publication_order_counts_compatibility_and_preservation(self):
        original = snapshot(self.dataset)
        root = self.run_fixture()
        protected = snapshot(root)
        calls = self.calls.copy()
        with patch.dict(llm._BACKENDS, {}, clear=True), redirect_stdout(StringIO()):
            finalize.main(["--run", str(root)])
            transcripts.main(["--finalized-run", str(root), "--dataset", str(self.dataset), "--n", "4"])
        self.assertEqual(self.calls, calls)
        manifest = checked(root / "results/completion.json")
        self.assertEqual(manifest["row_counts"], dict.fromkeys(MODES, 4))
        self.assertEqual(manifest["modes"], list(MODES))
        self.assertEqual(manifest["results_schema_version"], 3)
        self.assertEqual(manifest["run_fingerprint"], read(root / "run.json")["run_fingerprint"])
        self.assertEqual(set(manifest["artifact_sha256"]), {m + ".json" for m in MODES} | {"summary.json"})
        for name, digest in manifest["artifact_sha256"].items():
            self.assertEqual(digest, sha256((root / "results" / name).read_bytes()).hexdigest())
        for mode in MODES:
            rows = read(root / "results" / (mode + ".json"))
            self.assertEqual([r["task_id"] for r in rows], self.ids)
            for row in rows:
                checkpoint = checked(execution.checkpoint_path(root, mode, row["task_id"]))
                self.assertEqual(checkpoint, {k: v for k, v in row.items() if k not in ("score_status", "step_reference_status", "split")})
        metrics = read(root / "results/summary.json")["modes"]["ask"]
        self.assertEqual(metrics["coverage"], {"expected_tasks": 4, "terminal_checkpoints": 4,
            "valid_final_answers": 2, "successfully_scored_episodes": 1, "model_failures": 2,
            "infrastructure_failures": 1, "judge_failures": 1, "unscored_episodes": 3, "missing_scores": 2})
        self.assertEqual((metrics["n"], metrics["completed"], metrics["top1"], metrics["top3"]), (4, 1, .25, .25))
        self.assertEqual((metrics["n_excluding_symptom_solved"], metrics["top1_excluding_symptom_solved"]), (3, 0))
        self.assertEqual(metrics["mean_questions_asked"], .25)
        self.assertEqual(metrics["n_step_scored"], 0)
        full = read(root / "results/summary.json")["modes"]["full_protocol"]
        self.assertEqual((full["n_step_scored"], full["step_accuracy"]), (2, 1))
        journal = (root / "ask_transcripts.md").read_text()
        self.assertIn("Verified finalized run", journal)
        self.assertIn("Reference label.", journal)
        self.assertIn("No lab response recorded", journal)
        self.assertIn("Recorded model_failure at judge", journal)
        self.assertIn("no judge score", journal)
        self.assertIn("Replace label.", journal)
        self.assertNotIn("judge: **?**", journal)
        rows = read(root / "results/ask.json")
        self.assertIsNone(rows[0]["score"])
        self.assertEqual(rows[0]["episode"]["final"]["fixes"], ["Replace label."])
        self.assertEqual([r["score_status"] for r in rows], ["unavailable", "unavailable", "no_answer_miss", "judged"])
        self.assertEqual(snapshot(self.dataset), original)
        self.assertEqual(protected, {p: (root / p).read_bytes() for p in protected})
        self.assertEqual(checked(root / "execution.json")["status"], "execution-finished")

    def test_hand_calculated_mixed_scoring(self):
        # Cases A/B/C: rank-one hit, rank-two hit, judged miss.
        # D/E: omitted and invalid step. F/G/I: judge, solver and transport failures.
        # Z has no reference step. The cohort order is explicit.
        cases = {"A": (["4"], "Step 4."), "B": (["4b"], "4(b)"), "C": (["41"], "4.1"),
                 "D": (["4"], None), "E": (["4"], ["4"]), "F": (["4"], "Step 4."),
                 "G": (["4"], None), "I": (["4"], None), "Z": ([], 4)}
        put(self.ids_file, list(cases))
        for tid, (refs, _) in cases.items():
            public = {"task_id": tid, "opening": f"Item [{tid}]", "split": "test", "budget": 1}
            put(self.dataset / "public" / f"{tid}.json", public)
            put(self.dataset / "private" / f"{tid}.json", dict(public, pmcid="item", status="accepted",
                symptom_solved=tid == "A", fixes=[{"id": "F1", "fix": "Internal reference."}], step_refs=refs))

        def solver(system, messages):
            self.assertNotIn("private explanation", str(messages) + system)
            self.assertNotIn("Internal reference.", str(messages) + system)
            tid = next(t for t in cases if f"Item [{t}]" in messages[0]["content"])
            if tid == "G":
                raise llm.Refusal("fixture refusal")
            if tid == "I":
                raise OSError("scripted transport fault")
            fixes = ["Replace label", "Check label"] if tid == "B" else ["Replace label"]
            return json.dumps({"action": {"type": "answer", "fixes": fixes, "step": cases[tid][1]}})

        def judge(system, messages):
            tid = next(t for t in cases if f"Item [{t}]" in messages[0]["content"])
            if tid == "F":
                raise llm.Refusal("scripted judge refusal")
            matches = ["none", "F1"] if tid == "B" else ["F1" if tid in ("A", "E") else "none"]
            return json.dumps({"matches": [{"proposal": f"P{i}", "matches": m, "rationale": "private explanation"}
                                           for i, m in enumerate(matches, 1)]})

        with patch.dict(llm.MockBackend.handlers, {"solver": solver, "judge": judge}):
            root = self.run_fixture(["full_protocol"])
        with patch.dict(llm._BACKENDS, {}, clear=True):
            finalize.finalize_run(root)
            transcript, _ = transcripts.finalized_transcripts(root, 9)
        result = read(root / "results/summary.json")["modes"]["full_protocol"]
        aware = result.pop("failure_aware")
        steps = result.pop("corrected_step")
        coverage = result.pop("coverage")
        counts = result.pop("metadata_coverage")
        splits = counts.pop("by_split")
        self.assertEqual(splits, {"test": counts})
        self.assertEqual(counts, {"symptom_solved": {"true": 1, "false": 8, "unknown": 0},
                                                       "step_refs": {"present": 8, "empty": 1, "unknown": 0}})
        self.assertEqual(result, {"n": 9, "completed": 6, "top1": 2/9, "top3": 3/9,
            "top1_excluding_symptom_solved": 1/8, "n_excluding_symptom_solved": 8,
            "mean_questions_asked": 0, "step_accuracy": 3/4, "n_step_scored": 4})
        self.assertEqual(coverage, {"expected_tasks": 9, "terminal_checkpoints": 9, "valid_final_answers": 7,
            "successfully_scored_episodes": 6, "model_failures": 2, "infrastructure_failures": 1,
            "judge_failures": 1, "unscored_episodes": 3, "missing_scores": 2})

        def fraction(n, d):
            return {"numerator": n, "denominator": d, "value": n / d}
        self.assertEqual(aware, {"unresolved_non_infrastructure_outcomes": 1,
            "top1_excluding_infrastructure_failures": {"numerator": None, "denominator": 8, "value": None},
            "top3_excluding_infrastructure_failures": {"numerator": None, "denominator": 8, "value": None},
            "top1_excluding_infrastructure_and_support_failures": fraction(2, 7),
            "top3_excluding_infrastructure_and_support_failures": fraction(3, 7),
            "top1_among_judged": fraction(2, 6), "top3_among_judged": fraction(3, 6),
            "valid_final_answer_coverage": fraction(7, 9), "successful_scoring_coverage": fraction(6, 9),
            "failures_by_stage": {"agent": {"model_failure": 1, "infrastructure_failure": 1},
                                  "gatekeeper": {"model_failure": 0, "infrastructure_failure": 0},
                                  "judge": {"model_failure": 1, "infrastructure_failure": 0}}})
        self.assertEqual(steps, {"eligible_tasks": 8, "valid_predictions": 4, "confirmed_correct": 3,
            "unresolved_comparisons": 0, "accuracy_all_eligible": fraction(3, 8),
            "accuracy_valid_predictions": fraction(3, 4), "prediction_coverage": fraction(4, 8)})
        rows = {r["task_id"]: r for r in read(root / "results/full_protocol.json")}
        self.assertEqual(list(rows), list(cases))
        self.assertEqual(rows["B"]["judge_decisions"], [{"proposal": "P1", "matches": "none", "rationale": "private explanation"},
                                                       {"proposal": "P2", "matches": "F1", "rationale": "private explanation"}])
        self.assertIsNone(rows["F"]["score"])
        self.assertIsNone(rows["F"]["judge_decisions"])
        self.assertTrue(rows["F"]["step_evaluation"]["correct"])
        self.assertFalse(rows["C"]["step_evaluation"]["correct"])
        self.assertEqual(rows["E"]["step_evaluation"]["prediction_status"], "invalid")
        self.assertEqual(rows["D"]["step_evaluation"]["prediction_status"], "missing")
        self.assertIn("Judge rationale: private explanation", transcript.read_text())
        self.assertIn("Historical step correct: False", transcript.read_text())
        self.assertIn("Corrected step assessment: correct", transcript.read_text())

    def test_support_failures_and_empty_denominators(self):
        def refusing_lab(*_):
            raise llm.Refusal("scripted gatekeeper refusal")
        put(self.ids_file, ["G"])
        with patch.dict(llm.MockBackend.handlers, {"lab": refusing_lab}):
            root = self.run_fixture(["ask"])
        finalize.finalize_run(root)
        aware = read(root / "results/summary.json")["modes"]["ask"]["failure_aware"]
        self.assertEqual(aware["failures_by_stage"]["gatekeeper"]["model_failure"], 1)
        for name in ("top1_excluding_infrastructure_and_support_failures", "top3_excluding_infrastructure_and_support_failures",
                     "top1_among_judged", "top3_among_judged"):
            self.assertEqual(aware[name], {"numerator": 0, "denominator": 0, "value": None})
        self.assertEqual(aware["valid_final_answer_coverage"], {"numerator": 0, "denominator": 1, "value": 0})

    def test_previous_checkpoint_schema_verifies_without_upgrade(self):
        root = self.run_fixture(["ask"])
        for path in (root / "checkpoints/ask").glob("*.json"):
            record = checked(path)
            record.pop("step_evaluation")
            record.pop("judge_decisions")
            put(path, seal({**record, "version": 2}))
        with self.assertRaisesRegex(ValueError, "schema"):
            finalize.finalize_run(root)
        # Model a genuinely older preparation with no registered-evidence or accounting-v2 contract.
        from bioloopbench.entrytasks.preflight import digest_json
        meta = read(root / "run.json")
        meta.pop("run_fingerprint")
        meta.pop("scoring_evidence")
        meta.update(format_version=2, cache_policy=execution.LEGACY_EXECUTION_POLICY)
        fingerprint = digest_json(meta)
        put(root / "run.json", {**meta, "run_fingerprint": fingerprint})
        for path in [root / "execution.json", *(root / "checkpoints/ask").glob("*.json")]:
            put(path, seal({**checked(path), "run_fingerprint": fingerprint}))
        self.assertEqual(finalize.finalize_run(root)["results_schema_version"], 1)
        before = snapshot(root / "results")
        self.assertNotIn("failure_aware", read(root / "results/summary.json")["modes"]["ask"])
        transcripts.finalized_transcripts(root, 4)
        finalize.finalize_run(root)
        self.assertEqual(before, snapshot(root / "results"))

    def test_missing_scoring_metadata_distinct_from_false_and_empty(self):
        states = {"H": {}, "G": {"symptom_solved": None, "step_refs": None},
                  "S": {"symptom_solved": False, "step_refs": []}}
        for tid, values in states.items():
            path = self.dataset / "private" / (tid + ".json")
            task = read(path)
            del task["symptom_solved"], task["step_refs"]
            put(path, {**task, **values})
        for folder in ("private", "public"):
            path = self.dataset / folder / "H.json"
            # Separate article, so the synthetic mixed cohort respects the article split.
            task = {**read(path), "split": "development"}
            if folder == "private":
                task["pmcid"] = "other"
            put(path, task)
        (self.dataset / "protocols/other.txt").write_text("Second inventory.")
        root = prepare_run(self.dataset, "mock:solver", ["full_protocol"], "all", task_ids=self.ids_file)
        evidence = read(root / "run.json")["scoring_evidence"]
        for key in ("step_refs", "symptom_solved"):
            self.assertNotIn(key, evidence["H"])
            self.assertIsNone(evidence["G"][key])
        execution.execute_run(self.dataset, root)
        finalize.finalize_run(root)
        metrics = read(root / "results/summary.json")["modes"]["full_protocol"]
        splits = metrics["metadata_coverage"].pop("by_split")
        for split in ("development", "test"):
            self.assertEqual(splits[split]["step_refs"]["unknown"], 1)
            self.assertEqual(splits[split]["symptom_solved"]["unknown"], 1)
        self.assertEqual(metrics["metadata_coverage"], {"symptom_solved": {"true": 0, "false": 2, "unknown": 2},
                                                      "step_refs": {"present": 1, "empty": 1, "unknown": 2}})
        self.assertEqual(metrics["n_excluding_symptom_solved"], 4)  # historical denominator
        self.assertEqual(metrics["corrected_step"]["eligible_tasks"], 1)
        for row in read(root / "results/full_protocol.json"):
            if row["task_id"] in ("H", "G"):
                self.assertIsNone(row["symptom_solved"])
                self.assertIsNone(row["step_evaluation"]["reference_labels"])
                self.assertEqual(row["step_reference_status"], "unknown")
        transcript, _ = transcripts.finalized_transcripts(root, 4)
        self.assertIn("reference-step metadata unavailable", transcript.read_text())

    def test_registered_evidence_and_episode_termination_reject_resealed_changes(self):
        root = self.run_fixture()
        for mode, tid, defect in (("full_protocol", "H", "foreign fix"), ("full_protocol", "H", "fix count"),
                                  ("full_protocol", "H", "step verdict"), ("full_protocol", "H", "calibration"),
                                  ("full_protocol", "H", "step label"), ("ask", "H", "remaining"),
                                  ("ask", "H", "post-budget"), ("ask", "H", "free answer"),
                                  ("ask", "G", "missing question"), ("ask", "G", "termination")):
            path = root / "checkpoints" / mode / (tid + ".json")
            original = path.read_bytes()
            cp = checked(path)
            episode = cp["episode"]
            turns = episode["rounds"]
            if defect == "foreign fix":
                cp["judge_decisions"][0]["matches"] = cp["score"]["matches"][0] = "unregistered"
            elif defect == "fix count":
                cp["score"]["n_reference_fixes"] += 1
            elif defect == "step verdict":
                cp["score"]["step_correct"] = False
            elif defect == "calibration":
                cp["symptom_solved"] = False
            elif defect == "step label":
                cp["step_evaluation"].update(reference_labels=["2"], reference_keys=["2"], correct=False)
                cp["score"]["step_correct"] = False
            elif defect == "remaining":
                turns[0]["result"]["remaining_budget"] = 99
            elif defect == "post-budget":
                turns.insert(1, turns[0])
                cp["score"]["questions_asked"] = episode["questions_asked"] = 2
            elif defect == "free answer":
                turns[0]["result"].update(consumed=False, remaining_budget=1)
                cp["score"]["questions_asked"] = episode["questions_asked"] = 0
            elif defect == "missing question":
                turns.clear()
            else:
                episode["status"] = "no_answer"
            with self.subTest(defect=defect):
                put(path, seal(cp))
                with self.assertRaises(ValueError):
                    finalize.finalize_run(root)
                self.assertFalse((root / "results").exists())
                path.write_bytes(original)
        finalize.finalize_run(root)

    def test_refusal_allowance_replayed_during_finalization(self):
        put(self.ids_file, ["H"])
        def solver(_, messages):
            if len(messages) <= 7:
                return '{"action":{"type":"ask","question":"Which label?"}}'
            return '{"action":{"type":"answer","fixes":["Label"]}}'
        with patch.dict(llm.MockBackend.handlers, {"solver": solver, "lab": lambda *_: '{"kind":"refuse","answer":"x"}'}):
            root = self.run_fixture(["ask"])
        path = root / "checkpoints/ask/H.json"
        row = checked(path)
        turns = row["episode"]["rounds"]
        self.assertEqual([t["result"]["consumed"] for t in turns[:-1]], [False, False, False, True])
        finalize.expected_results(root)
        turns[3]["result"].update(consumed=False, remaining_budget=1)
        row["episode"]["questions_asked"] = row["score"]["questions_asked"] = 0
        put(path, seal(row))
        with self.assertRaisesRegex(ValueError, "budget"):
            finalize.finalize_run(root)

    def test_private_decisions_and_solver_attribution_across_modes(self):
        put(self.ids_file, ["H", "S", "G"])
        seen = set()
        def guarded(role):
            def respond(system, messages):
                seen.add(role)
                self.assertNotIn("private judge detail", system + str(messages))
                self.assertNotIn("Reference label.", system + str(messages))
                return self.handler(role)(system, messages)
            return respond
        def judge(*_):
            return '{"matches":[{"proposal":"P1","matches":"F1","rationale":"private judge detail"}]}'
        with patch.dict(llm.MockBackend.handlers, {"solver": guarded("solver"), "lab": guarded("lab"), "judge": judge}):
            root = self.run_fixture(["symptom_only", "ask"])
        finalize.finalize_run(root)
        self.assertEqual(seen, {"solver", "lab"})
        aware = read(root / "results/summary.json")["modes"]["ask"]["failure_aware"]
        self.assertEqual(aware["failures_by_stage"]["agent"]["model_failure"], 1)  # Malformed solver reply.
        self.assertEqual(aware["failures_by_stage"]["gatekeeper"]["infrastructure_failure"], 1)
        self.assertEqual(aware["unresolved_non_infrastructure_outcomes"], 0)
        for name in ("top1_excluding_infrastructure_failures", "top3_excluding_infrastructure_failures"):
            self.assertEqual(aware[name], {"numerator": 1, "denominator": 2, "value": .5})
        # Paired judged cohort can be recovered from the verified rows alone.
        cohorts = [{r["task_id"] for r in read(root / "results" / f"{m}.json") if r["score_status"] == "judged"}
                   for m in ("symptom_only", "ask")]
        self.assertEqual(cohorts, [{"H", "G"}, {"H"}])

    def test_judge_interruption_and_verified_scoring_evidence(self):
        put(self.ids_file, ["H"])
        root = prepare_run(self.dataset, "mock:solver", ["full_protocol"], task_ids=self.ids_file)
        def interrupted(*_):
            raise llm.BudgetExceeded("offline interruption")
        with patch.dict(llm.MockBackend.handlers, {"judge": interrupted}), self.assertRaises(llm.BudgetExceeded):
            execution.execute_run(self.dataset, root)
        path = execution.checkpoint_path(root, "full_protocol", "H")
        pending = checked(path)
        self.assertEqual(pending["outcome"], "awaiting_judge")
        self.assertTrue(pending["step_evaluation"]["correct"])
        self.assertIsNone(pending["judge_decisions"])
        execution.execute_run(self.dataset, root, resume=True)
        record = checked(path)
        self.assertEqual(record["step_evaluation"], pending["step_evaluation"])
        self.assertIsNone(record["judge_decisions"][0]["rationale"])
        for change in ({"step_evaluation": {**record["step_evaluation"], "correct": False}},
                       {"judge_decisions": [{"proposal": "P1", "matches": "none", "rationale": None}]}):
            put(path, seal({**record, **change}))
            with self.assertRaises(ValueError):
                finalize.finalize_run(root)
        self.assertFalse((root / "results").exists())

    def test_subset_repeat_and_offline_reader(self):
        root = self.run_fixture(["full_protocol"])
        first = finalize.finalize_run(root)
        files = snapshot(root)
        mtimes = {p: (root / p).stat().st_mtime_ns for p in files}
        self.assertEqual(first, finalize.finalize_run(root))
        self.assertEqual(files, snapshot(root))
        self.assertEqual(mtimes, {p: (root / p).stat().st_mtime_ns for p in files})
        path, counts = transcripts.finalized_transcripts(root, 4)
        self.assertEqual(sum(counts.values()), 4)
        self.assertIn("Answer with the full protocol", path.read_text())
        self.assertNotIn("### Reference fixes", path.read_text())
        self.assertEqual(set(first["artifact_sha256"]), {"full_protocol.json", "summary.json"})
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        subprocess.run(["git", "check-ignore", "-q", "local/ask_transcripts.md"], check=True)

    def test_rejects_incomplete_nonterminal_and_checkpoint_set_errors(self):
        root = self.run_fixture(["ask"])
        other = self.run_fixture(["ask"])
        path = root / "checkpoints/ask/J.json"
        saved = path.read_bytes()
        status = root / "execution.json"
        status_bytes = status.read_bytes()
        for change in ({"status": "incomplete"}, {"status": "running"}, {"checkpoints": []},
                       {"checkpoints": list(reversed(checked(status)["checkpoints"]))}):
            with self.subTest(change=change):
                put(status, seal({**checked(status), **change}))
                with self.assertRaises(ValueError):
                    finalize.finalize_run(root)
                status.write_bytes(status_bytes)
        foreign = (other / "checkpoints/ask/J.json").read_bytes()
        for value in (None, b"invalid", foreign):
            if value is None:
                path.unlink()
            else:
                path.write_bytes(value)
            with self.assertRaises(ValueError):
                finalize.finalize_run(root)
            path.write_bytes(saved)
        for change in ({"outcome": "awaiting_judge", "failure_stage": None, "error_type": None},
                       {"task_id": "G"}, {"version": 1}):
            put(path, seal({**checked(path), **change}))
            with self.assertRaises(ValueError):
                finalize.finalize_run(root)
            path.write_bytes(saved)
        for name in ("duplicate.json", ".pending-copy.json"):
            extra = path.parent / name
            extra.write_bytes(saved)
            with self.assertRaises(ValueError):
                finalize.finalize_run(root)
            extra.unlink()
        self.assertFalse((root / "results").exists())

    def test_lock_and_interruption_during_manifest(self):
        root = self.run_fixture(["ask"])
        old = snapshot(root)
        writes = []
        def interrupted(path, value):
            writes.append(path.name)
            if path.name == "completion.json":
                raise KeyboardInterrupt()
            put(path, value)
        with exclusive(root), self.assertRaisesRegex(ValueError, "locked"):
            finalize.finalize_run(root)
        with patch.object(finalize, "put", interrupted), self.assertRaises(KeyboardInterrupt):
            finalize.finalize_run(root)
        self.assertEqual(writes[-1], "completion.json")
        self.assertFalse((root / "results").exists())
        self.assertEqual(snapshot(root), old)
        with self.assertRaises(ValueError):
            transcripts.finalized_transcripts(root, 1)
        self.assertEqual(finalize.finalize_run(root)["status"], "finalized")

    def test_process_exit_before_publication(self):
        root = self.run_fixture(["symptom_only"])
        original = snapshot(root)
        program = """
import os, sys
from bioloopbench.entrytasks import finalize
write = finalize.put
def crash(path, value):
    write(path, value)
    if path.name == 'completion.json':
        os._exit(71)
finalize.put = crash
finalize.finalize_run(sys.argv[1])
"""
        result = subprocess.run([sys.executable, "-B", "-c", program, str(root)], timeout=15)
        self.assertEqual(result.returncode, 71)
        self.assertFalse((root / "results").exists())
        self.assertEqual(finalize.finalize_run(root)["status"], "finalized")
        self.assertEqual(original, {p: (root / p).read_bytes() for p in original})

    def test_inconsistent_resealed_score_and_turn_rejected(self):
        root = self.run_fixture(["ask"])
        path = execution.checkpoint_path(root, "ask", "H")
        original = checked(path)
        for patch_record in ({"score": {**original["score"], "top1": False}},
                             {"episode": {**original["episode"], "rounds": []}},
                             {"episode": {**original["episode"], "questions_asked": 9}}):
            put(path, seal({**original, **patch_record}))
            with self.assertRaises(ValueError):
                finalize.finalize_run(root)
        self.assertFalse((root / "results").exists())

    def test_rejects_mixed_stale_and_modified_publication_without_overwrite(self):
        root = self.run_fixture(["ask"])
        other = self.run_fixture(["ask"])
        finalize.finalize_run(root)
        finalize.finalize_run(other)
        dest = root / "results"
        manifest_path = dest / "completion.json"
        rows_path = dest / "ask.json"
        saved = snapshot(dest)
        def reject():
            before = snapshot(dest)
            for call in (lambda: finalize.finalize_run(root), lambda: transcripts.finalized_transcripts(root, 1)):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    call()
            self.assertEqual(snapshot(dest), before)
        for name in ("completion.json", "ask.json", "summary.json"):
            p = dest / name
            p.write_bytes((other / "results" / name).read_bytes())
            reject()
            p.write_bytes(saved[Path(name)])
        rows_path.write_bytes(rows_path.read_bytes() + b" ")
        reject()
        rows = list(reversed(read(rows_path)))
        put(rows_path, rows)
        manifest = checked(manifest_path)
        manifest["artifact_sha256"]["ask.json"] = sha256(rows_path.read_bytes()).hexdigest()
        put(manifest_path, seal(manifest))
        reject()  # Even matching file hashes cannot validate reordered rows.
        for p, content in saved.items():
            (dest / p).write_bytes(content)
        extra = dest / "symptom_only.json"
        put(extra, [])
        reject()
        extra.unlink()
        manifest_path.unlink()
        reject()

    def test_transcript_rejects_changed_reference_cohort_and_checkpoint(self):
        root = self.run_fixture(["ask"])
        finalize.finalize_run(root)
        path, _ = transcripts.finalized_transcripts(root, 4, self.dataset)
        original = path.read_bytes()
        private = self.dataset / "private/J.json"
        private.write_bytes(private.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "reference"):
            transcripts.finalized_transcripts(root, 4, self.dataset)
        for name in ("cohort.json", "run.json", "checkpoints/ask/J.json"):
            p = root / name
            old = p.read_bytes()
            put(p, [])
            with self.assertRaises(ValueError):
                transcripts.finalized_transcripts(root, 4)
            p.write_bytes(old)
        self.assertEqual(path.read_bytes(), original)

    def test_legacy_reader_labels_provenance(self):
        root = self.run_fixture(["ask"])
        finalize.finalize_run(root)
        rows = read(root / "results/ask.json")
        legacy = self.dataset / "results/mock_solver/ask.json"
        put(legacy, [{"episode": r["episode"], "score": r["score"]} for r in rows if r["outcome"] == "completed"])
        path, _ = transcripts.compile_transcripts(self.dataset, "mock:solver", 4)
        self.assertIn("Provenance unverified", path.read_text())
        self.assertIn("judge: **F1**", path.read_text())
        put(legacy, rows)
        with self.assertRaisesRegex(ValueError, "Managed rows"):
            transcripts.compile_transcripts(self.dataset, "mock:solver", 4)
