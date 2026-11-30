"""Publish or reverify results from terminal entry-task checkpoints, entirely offline."""
import argparse
import inspect
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
import tempfile

from ..validate import parse_json
from .agent import _check_turn
from .env import AskEnvironment
from .judge import historical_step_correct
from .evaluate import summarise
from .execution import checkpoint_path, checkpoints, frozen_run
from .execution_store import checked, exclusive, put, seal, sync_dir
from .preflight import digest_json
from .spending import ReplyCache
from .reporting import failure_aware_summary, step_summary

RESULTS_VERSION = 3


def verify_turns(episode, mode, failure_stage, budget=None):
    """Check recorded turns without consulting a model or reconstructing missing replies."""
    questions = refusals = 0
    unanswered = False
    observed_final = None
    rounds = episode["rounds"]
    for i, turn in enumerate(rounds):
        action = turn.get("action") if isinstance(turn, dict) else None
        if not isinstance(action, dict) or _check_turn(turn, can_ask=mode == "ask" and (budget is None or questions < budget)):
            raise ValueError("Invalid recorded action")
        last = i == len(rounds) - 1
        if action.get("type") == "answer":
            fixes = action.get("fixes")
            if not last or (budget is not None and "result" in turn):
                raise ValueError("Invalid recorded final turn")
            observed_final = {"fixes": [f.strip() for f in fixes], "step": action.get("step") if mode == "full_protocol" else None}
        else:
            reply = turn.get("result")
            if reply is None and last and failure_stage == "gatekeeper":
                unanswered = True
                continue
            if (not isinstance(reply, dict) or reply.get("kind") not in ("answer", "not_recorded", "refuse")
                    or type(reply.get("consumed")) is not bool or not isinstance(reply.get("answer"), str)):
                raise ValueError("Invalid recorded gatekeeper exchange")
            if budget is not None:
                refusals += reply["kind"] == "refuse"
                consumed = reply["kind"] != "refuse" or refusals > AskEnvironment.MAX_REFUSALS
                if (reply["consumed"] != consumed or type(reply.get("remaining_budget")) is not int
                        or reply["remaining_budget"] != budget - questions - consumed):
                    raise ValueError("Invalid question-budget transition")
            questions += reply["consumed"]
    if budget is not None and unanswered != (failure_stage == "gatekeeper"):
        raise ValueError("Episode termination disagrees with gatekeeper failure")
    if digest_json(observed_final) != digest_json(episode["final"]) or questions != episode["questions_asked"]:
        raise ValueError("Episode differs from its recorded turns")


def result_row(record, evidence=None):
    if record["version"] not in (2, 3, 4):
        raise ValueError("Checkpoint lacks frozen symptom_solved provenance")
    outcome = record["outcome"]
    if outcome == "awaiting_judge":
        raise ValueError("Nonterminal checkpoint")
    episode, score = record["episode"], record["score"]
    if not isinstance(episode, dict) or type(episode.get("questions_asked")) is not int or episode["questions_asked"] < 0:
        raise ValueError("Invalid terminal episode")
    budget = None
    if record["version"] == 4:
        if not evidence or record["symptom_solved"] is not evidence.get("symptom_solved"):
            raise ValueError("Calibration flag differs from registered evidence")
        budget = evidence["budget"] if record["mode"] == "ask" else 0
        refs = evidence.get("step_refs")
        if record["mode"] == "full_protocol" and record["step_evaluation"]["reference_labels"] != refs:
            raise ValueError("Step labels differ from registered evidence")
        record = {**record, "split": evidence["split"], "step_reference_status": "unknown" if refs is None else "present" if refs else "empty"}
        if record["failure_stage"] in ("agent", "gatekeeper"):
            expected_status = "error" if (outcome == "model_failure" and record["failure_stage"] == "agent") else "incomplete"
            if episode["status"] != expected_status:
                raise ValueError("Episode termination disagrees with recorded failure")
    verify_turns(episode, record["mode"], record["failure_stage"], budget)
    final = episode["final"]
    expects_answer = outcome == "completed" or record["failure_stage"] == "judge"
    if ((final is not None) != expects_answer or (episode["status"] == "completed") != expects_answer
            or episode["status"] not in ("completed", "incomplete", "error", "no_answer")):
        raise ValueError("Final answer conflicts with terminal outcome")
    if score is None:
        if outcome == "model_failure" and episode["status"] in ("error", "no_answer"):
            raise ValueError("Missing recorded no-answer score")
        return {**record, "score_status": "unavailable"}
    if outcome != "completed" and (outcome != "model_failure" or final is not None or episode["status"] not in ("error", "no_answer")):
        raise ValueError("Failed checkpoint contains an incompatible score")
    matches = score["matches"]
    if (not isinstance(matches, list) or len(matches) != (len(final["fixes"]) if final else 0)
            or not all(isinstance(m, str) and m for m in matches)
            or type(score["n_reference_fixes"]) is not int or score["n_reference_fixes"] < 1):
        raise ValueError("Invalid checkpoint matches")
    if evidence is not None:
        registered = evidence["fix_ids"]
        if score["n_reference_fixes"] != len(registered) or set(matches) - {"none", *registered}:
            raise ValueError("Judge matches disagree with registered reference fixes")
        if score["step_correct"] is not historical_step_correct(evidence.get("step_refs"), final):
            raise ValueError("Historical step verdict disagrees with registered evidence")
    hits = [i for i, m in enumerate(matches, 1) if m != "none"]
    rank = hits[0] if hits else None
    expected = {"first_match_rank": rank, "top1": rank == 1, "top3": rank is not None and rank <= 3,
                "fixes_recovered": len(set(matches) - {"none"}), "questions_asked": episode["questions_asked"]}
    if (digest_json(expected) != digest_json({k: score[k] for k in expected})
            or score["fixes_recovered"] > score["n_reference_fixes"]
            or (score["step_correct"] is not None and
                (type(score["step_correct"]) is not bool or record["mode"] != "full_protocol" or not final))):
        raise ValueError("Inconsistent stored score")
    return {**record, "score_status": "judged" if final else "no_answer_miss"}


def mode_summary(rows, expected):
    metrics = []
    for row in rows:
        # The legacy executor substitutes this miss when a worker raises. Keep it
        # confined to aggregation; the published score retains its actual value.
        score = row["score"]
        status = row["episode"]["status"]
        if score is None:
            score = {"top1": False, "top3": False, "step_correct": None, "questions_asked": 0}
            status = "error"
        metrics.append({**score, "status": status, "symptom_solved": row["symptom_solved"]})
    judged = sum(r["score_status"] == "judged" for r in rows)
    coverage = {"expected_tasks": expected, "terminal_checkpoints": len(rows),
                "valid_final_answers": sum(r["episode"]["final"] is not None for r in rows),
                "successfully_scored_episodes": judged,
                "model_failures": sum(r["outcome"] == "model_failure" for r in rows),
                "infrastructure_failures": sum(r["outcome"] == "infrastructure_failure" for r in rows),
                "judge_failures": sum(r["failure_stage"] == "judge" for r in rows),
                "unscored_episodes": len(rows) - judged,
                "missing_scores": sum(r["score"] is None for r in rows)}
    return {**summarise(metrics), "coverage": coverage}


def metadata_coverage(rows):
    return {"symptom_solved": {name: sum(r["symptom_solved"] is v for r in rows)
                               for name, v in (("true", True), ("false", False), ("unknown", None))},
            "step_refs": {name: sum(r["step_reference_status"] == name for r in rows)
                          for name in ("present", "empty", "unknown")}}


def expected_results(root):
    """Read under the run lock. Resolve all paths from the frozen cohort and supported modes."""
    cp_root = root / "checkpoints"
    for name in ("cohort.json", "run.json", "execution.json", "checkpoints", "results"):
        if (root / name).is_symlink():
            raise ValueError(f"Linked run component: {name}")
    meta, ids = frozen_run(root)
    fingerprint = meta["run_fingerprint"]
    modes = meta["evaluation"]["modes"]
    jobs = [(mode, tid) for mode in modes for tid in ids]
    ordered = [checkpoint_path(root, *job).relative_to(root).as_posix() for job in jobs]
    status = checked(root / "execution.json")
    if (status.get("status") != "execution-finished" or status.get("run_fingerprint") != fingerprint
            or status.get("checkpoints") != ordered):
        raise ValueError("Finalization requires the exact execution-finished checkpoint index")
    mode_dirs = {cp_root / m for m in modes}
    for p in cp_root.rglob("*"):
        if (p.is_symlink() or (p.is_dir() and p not in mode_dirs)
                or (p.name.startswith(".pending-") and not re.fullmatch(r"\.pending-[a-z0-9_]{8}", p.name))
                or not (p.is_dir() or p.is_file())):
            raise ValueError("Unexpected checkpoint path")
    model = meta["evaluation"]["models"]["agent"]["effective"]
    records = checkpoints(root, fingerprint, jobs, model)
    if set(records) != set(jobs):
        raise ValueError("Missing or unexpected terminal checkpoint")
    if meta["cache_policy"].get("accounting_version") == 2:
        for path in ("reply_cache", "reply_cache/requests.sqlite3", "ledger-progress.json", "usage.json"):
            if (root / path).is_symlink():
                raise ValueError("Linked financial evidence")
        cache = ReplyCache(root / "reply_cache", fingerprint, meta["evaluation"], set(jobs),
                           resume=True, inspect_only=True)
        try:
            cache.reconcile(records)
            if (cache.reason or status.get("ledger_progress") != cache.progress()
                    or checked(root / "usage.json") != cache.summary()):
                raise ValueError("Final spending evidence disagrees with ledger")
        finally:
            cache.db.close()
    versions = {r["version"] for r in records.values()}
    registered = meta["format_version"] == 3
    if (registered and versions != {4}) or (not registered and versions not in ({2}, {3})):
        raise ValueError("Missing or mixed checkpoint scoring schema")
    enhanced = versions != {2}
    identity = {"run_fingerprint": fingerprint, "results_schema_version": RESULTS_VERSION if registered else (2 if enhanced else 1)}
    aggregate_source = sha256(Path(__file__).with_name("evaluate.py").read_bytes()).hexdigest()
    frozen_aggregator = meta["code"]["source_sha256"].get("bioloopbench/entrytasks/evaluate.py")
    # The pre-correction CLI file also contained the unchanged summarise function.
    if (meta["cache_policy"].get("accounting_version") != 2
            and frozen_aggregator == "7346258fa090f2aa25b1b32b2b54bddbb4152bc63dcebd426f9a32a871644ea8"
            and sha256(inspect.getsource(summarise).encode()).hexdigest()
            == "b86aa054adc5652e57547a7049b994bfa8d3b08a5ee45eed08f31b259fef1316"):
        aggregate_source = frozen_aggregator
    if aggregate_source != frozen_aggregator:
        raise ValueError("Legacy aggregation source differs from the frozen run")
    summary = {**identity, "model": model, "split": meta["selection"]["effective_split"], "modes": {}}
    artifacts = {"summary.json": summary}
    flags = {}
    for mode in modes:
        rows = [result_row(records[mode, tid], meta["scoring_evidence"][tid] if registered else None) for tid in ids]
        for row in rows:
            if flags.setdefault(row["task_id"], row["symptom_solved"]) != row["symptom_solved"]:
                raise ValueError("Inconsistent checkpoint symptom_solved flag across modes")
        artifacts[mode + ".json"] = rows
        summary["modes"][mode] = mode_summary(rows, len(ids))
        if registered:
            counts = metadata_coverage(rows)
            counts["by_split"] = {split: metadata_coverage([r for r in rows if r["split"] == split])
                                  for split in sorted({r["split"] for r in rows})}
            summary["modes"][mode]["metadata_coverage"] = counts
        if enhanced:
            summary["modes"][mode]["failure_aware"] = failure_aware_summary(rows)
            if mode == "full_protocol":
                summary["modes"][mode]["corrected_step"] = step_summary(rows)
    manifest = {**identity, "status": "finalized", "run_id": root.name, "cohort_sha256": meta["cohort_sha256"],
                "execution_index_sha256": digest_json(status), "aggregation_source_sha256": aggregate_source, "modes": modes,
                "row_counts": {m: len(ids) for m in modes}}
    if meta["cache_policy"].get("accounting_version") == 2:
        manifest["accounting"] = {"ledger_progress": status["ledger_progress"],
                                  "usage_sha256": sha256((root / "usage.json").read_bytes()).hexdigest()}
    if enhanced:
        source = sha256(Path(__file__).with_name("reporting.py").read_bytes()).hexdigest()
        if source != meta["code"]["source_sha256"].get("bioloopbench/entrytasks/reporting.py"):
            raise ValueError("Metric reporting source differs from the frozen run")
        manifest["metric_reporting_source_sha256"] = source
    return meta, artifacts, manifest


def verify_publication(directory, artifacts, expected):
    """Check the exact published file set, byte hashes and checkpoint-derived content."""
    names = set(artifacts) | {"completion.json"}
    if (not directory.is_dir() or {p.name for p in directory.iterdir()} != names
            or any(p.is_symlink() or not p.is_file() for p in directory.iterdir())):
        raise ValueError("Incomplete or unexpected finalized result artifacts")
    manifest = checked(directory / "completion.json")
    if (any(digest_json(manifest.get(k)) != digest_json(v) for k, v in expected.items())
            or set(manifest) != set(expected) | {"artifact_sha256", "finalized_utc", "finalizer_source_sha256"}
            or set(manifest.get("artifact_sha256", {})) != set(artifacts)
            or not re.fullmatch(r"[0-9a-f]{64}", manifest["finalizer_source_sha256"])
            or datetime.fromisoformat(manifest["finalized_utc"]).utcoffset() != timezone.utc.utcoffset(None)):
        raise ValueError("Completion manifest does not match this run")
    for name, value in artifacts.items():
        data = (directory / name).read_bytes()
        if (sha256(data).hexdigest() != manifest["artifact_sha256"][name]
                or digest_json(parse_json(data)) != digest_json(value)):
            raise ValueError(f"Finalized artifact differs from its manifest or checkpoints: {name}")
    return manifest


def finalize_run(run):
    root = Path(run).resolve()
    with exclusive(root):
        _, artifacts, manifest = expected_results(root)
        dest = root / "results"
        if dest.exists():
            completed = verify_publication(dest, artifacts, manifest)
            sync_dir(root)
            return completed
        # Only the complete directory becomes visible. A killed process can leave
        # a private staging directory; a subsequent attempt uses a fresh one.
        with tempfile.TemporaryDirectory(dir=root, prefix=".finalizing-") as temporary:
            stage = Path(temporary) / "results"
            hashes = {}
            for name, content in artifacts.items():
                put(stage / name, content)
                hashes[name] = sha256((stage / name).read_bytes()).hexdigest()
            manifest.update(artifact_sha256=hashes, finalized_utc=datetime.now(timezone.utc).isoformat(),
                            finalizer_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
            put(stage / "completion.json", seal(manifest))
            stage.rename(dest)
            sync_dir(root)
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="execution-finished evaluation directory")
    args = parser.parse_args(argv)
    try:
        manifest = finalize_run(args.run)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{manifest['run_id']} finalized ({sum(manifest['row_counts'].values())} rows)")


if __name__ == "__main__":
    main()
