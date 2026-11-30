"""Execute or resume one fingerprinted evaluation. No aggregate result publication."""

import argparse
import json
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
import math
from pathlib import Path
import tempfile

from ..taskgen import llm
from ..validate import parse_json
from .agent import MODES, _run_episode
from .execution_store import checked, ensure_dir, exclusive, put, read, seal
from .judge import _score_episode
from .isolation import check_live
from .preflight import digest_json, identifier, prepare
from .protocol_view import RULES
from .reporting import step_assessment
from .run_state import EXECUTION_POLICY, LEGACY_EXECUTION_POLICY, code_state, configuration
from .spending import ProviderFailure, ReplyCache, SpendingPaused, empty_usage, require_authorization


def frozen_run(run):
    meta = read(run / "run.json")
    if not isinstance(meta, dict):
        raise ValueError("Invalid preparation record")
    fingerprint = meta.pop("run_fingerprint", None)
    if (meta.get("format_version") not in (2, 3) or meta.get("status") != "prepared"
            or meta.get("run_id") != run.name or meta.get("cache_policy") not in (LEGACY_EXECUTION_POLICY, EXECUTION_POLICY,
                    {**EXECUTION_POLICY, "accounting_version": 1})
            or digest_json(meta) != fingerprint):
        raise ValueError("Invalid or incompatible preparation record; prepare a new run")
    ids = read(run / "cohort.json")
    if (not isinstance(ids, list) or not ids or not all(identifier(t) for t in ids)
            or len(ids) != len(set(ids)) or digest_json(ids) != meta["cohort_sha256"]):
        raise ValueError("Changed frozen cohort")
    if meta["format_version"] == 3 and set(meta["scoring_evidence"]) != set(ids):
        raise ValueError("Missing or unexpected registered scoring evidence")
    modes = meta["evaluation"]["modes"]
    if not isinstance(modes, list) or not modes or any(m not in MODES for m in modes) or len(modes) != len(set(modes)):
        raise ValueError("Invalid frozen modes")
    return {**meta, "run_fingerprint": fingerprint}, ids


def verify(dataset, run):
    meta, ids = frozen_run(run)
    fingerprint = meta["run_fingerprint"]
    current = code_state()
    if (current["source_sha256"] != meta["code"]["source_sha256"]
            or current["prompt_sha256"] != meta["code"]["prompt_sha256"]
            or current["commit"] != meta["code"]["commit"]
            or (meta["require_clean"] and current["dirty"] is not False)):
        raise ValueError("Code or prompt provenance changed")
    selection = meta["selection"]
    manifest = run / "cohort.json" if selection["manifest_sha256"] else None
    cohort = prepare(dataset, selection["split_argument"], selection["limit"], manifest, snapshot=True)
    if meta.get("scoring_evidence") != cohort.scoring_evidence:
        raise ValueError("Registered scoring evidence unavailable or changed; prepare a new run")
    if meta.get("protocol_rules") != RULES or meta.get("protocol_views") != cohort.views:
        raise ValueError("Changed evaluation protocol view metadata")
    view_dir = run / "protocol-views"
    if cohort.protocol_texts or view_dir.exists():
        if (not view_dir.is_dir() or {p.name for p in view_dir.iterdir()} !=
                {article + ".txt" for article in cohort.protocol_texts}):
            raise ValueError("Missing or unexpected protocol view")
        for article, text in cohort.protocol_texts.items():
            if (view_dir / (article + ".txt")).read_bytes() != text.encode():
                raise ValueError("Published protocol view differs from verified XML projection")
    raw = (dataset / "config.json").read_bytes()
    cohort.fingerprints["config.json"] = sha256(raw).hexdigest()
    if (cohort.ids != ids or cohort.split != selection["effective_split"]
            or cohort.fingerprints != meta["input_file_sha256"]
            or digest_json(cohort.fingerprints) != meta["dataset_inputs_sha256"]):
        raise ValueError("Dataset or selected cohort changed")
    cfg = meta["evaluation"]
    roles = cfg["models"]
    overrides = {"models": {r: roles[r]["requested"] for r in ("gatekeeper", "judge")},
                 "model_revisions": {r: v["requested_revision"] for r, v in roles.items() if v["requested_revision"]},
                 "workers": cfg["workers"], "max_cost_usd": cfg["max_cost_usd"]}
    overrides["spending"] = cfg.get("spending")
    if cfg != configuration(roles["agent"]["requested"], cfg["modes"], parse_json(raw), overrides):
        raise ValueError("Effective execution settings or endpoint changed")
    return fingerprint, cfg, cohort


def valid_usage(usage):
    historical = {"requests", "hits", "input_tokens", "output_tokens", "reported_cost_usd"}
    return (isinstance(usage, dict) and usage.keys() in (historical, empty_usage().keys())
            and all(type(usage[k]) is int and usage[k] >= 0 for k in usage.keys() - {"reported_cost_usd"})
            and type(usage["reported_cost_usd"]) in (int, float)
            and math.isfinite(usage["reported_cost_usd"]) and usage["reported_cost_usd"] >= 0)


def checkpoint_path(root, mode, tid):
    return root / "checkpoints" / mode / (tid + ".json")


def registered_step(refs, final):
    assessment = step_assessment(refs if refs is not None else [], final)
    if refs is None:
        assessment.update(reference_labels=None, reference_keys=None)
    return assessment


def run_task(root, cache, mode, tid, inputs, previous):
    public, private, protocol = inputs
    roles = cache.cfg["models"]
    path = checkpoint_path(root, mode, tid)
    usage = cache.previous_usage.get((mode, tid), empty_usage()).copy()
    refs = private.get("step_refs")
    record = {"version": 4, "symptom_solved": private.get("symptom_solved"),
              "step_evaluation": registered_step(refs, None) if mode == "full_protocol" else None,
              "judge_decisions": None,
              "run_fingerprint": cache.fingerprint, "mode": mode, "task_id": tid,
              "episode": None, "score": None, "usage": usage, "failure_stage": None, "error_type": None}
    if previous:
        record.update(previous)
        record["usage"] = usage
    stage = "agent"
    model_error = None

    def request(model, messages, **kwargs):
        nonlocal stage
        if kwargs["tag"].startswith("entry_gatekeeper:"):
            stage = "gatekeeper"
        elif kwargs["tag"].startswith("entry_match:"):
            stage = "judge"
        else:
            stage = "agent"
        return cache.request((mode, tid), usage, stage, model, messages, **kwargs)

    def ask_json(*args, **kwargs):
        nonlocal model_error
        try:
            return llm.chat_json(*args, **kwargs, request=request)
        except llm.LLMError as exc:
            model_error = type(exc).__name__
            raise

    try:
        if previous is None:
            # Reconstruct only the current episode's prefix, in chronological order,
            # from durable replies. A crashed attempt's facts never seed the restart.
            record["episode"] = {}
            with tempfile.TemporaryDirectory(dir=root / "facts") as facts:
                episode = _run_episode(public, protocol, roles["agent"]["effective"], roles["gatekeeper"]["effective"],
                                      mode=mode, facts_dir=facts, ask_json=ask_json, episode_record=record["episode"])
            if episode["status"] == "completed":
                if mode == "full_protocol":
                    record["step_evaluation"] = registered_step(refs, episode["final"])
                record["outcome"] = "awaiting_judge"
                put(path, seal(record))
            else:
                episode.pop("error", None)
                record.update(outcome="model_failure", failure_stage="agent", error_type=model_error or episode["status"])
        stage = "judge"
        decisions = []
        record["score"] = _score_episode(private, record["episode"], roles["judge"]["effective"],
                                        ask_json=ask_json, decisions=decisions)
        record["judge_decisions"] = decisions or None
        if record["episode"]["status"] == "completed":
            record["outcome"] = "completed"
    except (ProviderFailure, llm.LLMError) as exc:
        record.update(outcome="infrastructure_failure" if isinstance(exc, ProviderFailure) else "model_failure",
                      failure_stage=stage, error_type=str(exc) if isinstance(exc, ProviderFailure) else type(exc).__name__)
    # BudgetExceeded, cancellation and local persistence errors propagate.
    put(path, seal(record))
    return record["outcome"]


def checkpoints(root, fingerprint, jobs, agent):
    expected = {checkpoint_path(root, *job): job for job in jobs}
    records = {}
    for path in (root / "checkpoints").rglob("*"):
        if path.is_dir() or path.name.startswith(".pending-"):
            continue
        record = checked(path)
        job = expected.get(path)
        outcome = record.get("outcome")
        if (not job or record.get("version") not in (1, 2, 3, 4) or record.get("run_fingerprint") != fingerprint
                or (record["version"] in (2, 3) and type(record.get("symptom_solved")) is not bool)
                or (record["version"] == 4 and type(record["symptom_solved"]) not in (bool, type(None)))
                or (record.get("mode"), record.get("task_id")) != job
                or outcome not in ("completed", "awaiting_judge", "model_failure", "infrastructure_failure")):
            raise ValueError(f"Foreign or invalid checkpoint: {path.name}")
        if not valid_usage(record.get("usage")):
            raise ValueError("Invalid checkpoint usage")
        episode = record["episode"]
        if episode is not None and (not isinstance(episode, dict) or episode.get("task_id") != job[1]
                or episode.get("mode") != job[0] or episode.get("agent_model") != agent
                or episode.get("sample") != 0 or not isinstance(episode.get("rounds"), list)):
            raise ValueError("Checkpoint episode identity mismatch")
        if outcome in ("completed", "awaiting_judge") or record["failure_stage"] == "judge":
            if not episode or episode.get("status") != "completed" or not isinstance(episode.get("final"), dict):
                raise ValueError("Missing completed agent response")
            fixes = episode["final"].get("fixes")
            if not isinstance(fixes, list) or not fixes or not all(isinstance(f, str) and f.strip() for f in fixes):
                raise ValueError("Invalid ranked fixes")
        if outcome.endswith("_failure"):
            if record["failure_stage"] not in ("agent", "gatekeeper", "judge") or not record["error_type"]:
                raise ValueError("Invalid checkpoint failure")
        elif record["failure_stage"] is not None or record["error_type"] is not None:
            raise ValueError("Unexpected checkpoint failure")
        score = record["score"]
        if outcome == "completed" or score is not None:
            if (not isinstance(score, dict) or set(score) != {"matches", "first_match_rank", "top1", "top3",
                    "fixes_recovered", "n_reference_fixes", "questions_asked", "step_correct"}
                    or outcome == "awaiting_judge"):
                raise ValueError("Invalid checkpoint score")
        if record["version"] >= 3:
            validate_scoring_evidence(record)
        records[job] = record
    return records


def validate_scoring_evidence(record):
    step = record["step_evaluation"]
    if record["mode"] == "full_protocol":
        if not isinstance(step, dict):
            raise ValueError("Missing step assessment")
        assess = registered_step if record["version"] == 4 else step_assessment
        expected = assess(step["reference_labels"], (record["episode"] or {}).get("final"))
        if digest_json(step) != digest_json(expected):
            raise ValueError("Inconsistent step assessment")
    elif step is not None:
        raise ValueError("Step assessment outside full_protocol")
    decisions = record["judge_decisions"]
    if record["outcome"] != "completed":
        if decisions is not None:
            raise ValueError("Judge decisions without a judged answer")
        return
    matches = record["score"]["matches"]
    if not isinstance(decisions, list) or not isinstance(matches, list) or len(decisions) != len(matches):
        raise ValueError("Judge decisions do not match score")
    for rank, (decision, match) in enumerate(zip(decisions, matches), 1):
        if (not isinstance(decision, dict) or set(decision) != {"proposal", "matches", "rationale"}
                or decision["proposal"] != f"P{rank}" or decision["matches"] != match
                or (decision["rationale"] is not None and not isinstance(decision["rationale"], str))):
            raise ValueError("Invalid recorded judge decision")


def schedule(jobs, workers, work, stopping):
    pending = set()
    jobs = iter(jobs)
    with ThreadPoolExecutor(workers) as pool:
        try:
            while True:
                for job in jobs:
                    pending.add(pool.submit(work, job))
                    if len(pending) == workers:
                        break
                if not pending:
                    return
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
        except BaseException:
            stopping.set()
            for future in pending:
                future.cancel()
            raise


def execute_run(dataset, run, *, resume=False):
    if Path(dataset).absolute() != Path(dataset).resolve():
        raise ValueError("Linked dataset path")
    dataset, root = Path(dataset).resolve(), Path(run).resolve()
    if root.is_relative_to(dataset) or dataset.is_relative_to(root):
        raise ValueError("Run and dataset must occupy separate directory trees")
    with exclusive(root):
        if any(p.is_symlink() for p in root.rglob("*")):
            raise ValueError("Linked files are not supported in execution directories")
        fingerprint, cfg, cohort = verify(dataset, root)
        status = root / "execution.json"
        prior = checked(status) if status.exists() else {"status": "prepared", "run_fingerprint": fingerprint}
        allowed = ("incomplete", "running") if resume else ("prepared",)
        if prior["run_fingerprint"] != fingerprint or prior["status"] not in allowed:
            raise ValueError(f"Cannot {'resume' if resume else 'execute'} run in state {prior['status']}")
        # A process can die in the first atomic status write, before any dispatch.
        if not resume:
            initial = {p.name for p in root.iterdir() if not (p.is_file() and p.name.startswith(".pending-"))}
            expected = {"run.json", "cohort.json"}
            if cohort.protocol_texts:
                expected.add("protocol-views")
            if initial != expected:
                raise ValueError("Unexpected pre-existing execution artifacts")
        jobs = [(mode, tid) for mode in cfg["modes"] for tid in cohort.ids]
        records = checkpoints(root, fingerprint, jobs, cfg["models"]["agent"]["effective"])
        if any(r["version"] != 4 for r in records.values()):
            raise ValueError("Incompatible execution checkpoint schema")
        require_authorization(cfg)
        check_live(cfg, cohort)

        def status_record(state, **fields):
            put(status, seal({"status": state, "run_fingerprint": fingerprint, **fields}))

        initializing = not resume or prior.get("initializing_accounting", False)
        if initializing:
            status_record("running", initializing_accounting=True)
        try:
            cache = ReplyCache(root / "reply_cache", fingerprint, cfg, set(jobs), resume=not initializing)
        except (ValueError, OSError, sqlite3.Error) as exc:
            status_record("incomplete", interruption=type(exc).__name__, initializing_accounting=initializing,
                          spending_stop="Cannot establish remaining authorization from the durable ledger")
            raise
        try:
            cache.reconcile(records)
        except BaseException:
            cache.db.close()
            raise
        try:
            status_record("running")
            if cache.reason:
                raise SpendingPaused(cache.reason)
            ensure_dir(root / "facts")
            missing = [j for j in jobs if j not in records or records[j]["outcome"] == "awaiting_judge"]

            def work(job):
                run_task(root, cache, *job, cohort.inputs[job[1]], records.get(job))

            for mode in cfg["modes"]:
                schedule((job for job in missing if job[0] == mode), cfg["workers"], work, cache.stopping)
            # Ordered references only. Aggregation and transcript publication are separate.
            ordered = [checkpoint_path(root, *job).relative_to(root).as_posix() for job in jobs]
            put(root / "usage.json", seal(cache.summary()))
            status_record("execution-finished", checkpoints=ordered, ledger_progress=cache.progress())
        except BaseException as exc:
            status_record("incomplete", interruption=type(exc).__name__, spending_stop=cache.reason)
            put(root / "usage.json", seal(cache.summary()))
            raise
        finally:
            cache.db.close()
        return {"run_id": root.name, "status": "execution-finished", "checkpoints": ordered}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", type=Path, metavar="PREPARED_RUN")
    action.add_argument("--resume", type=Path, metavar="INCOMPLETE_RUN")
    action.add_argument("--usage", type=Path, metavar="RUN", help="inspect durable usage without dispatch")
    args = parser.parse_args(argv)
    try:
        if args.usage:
            root = args.usage.resolve()
            meta, ids = frozen_run(root)
            cfg = meta["evaluation"]
            jobs = {(m, tid) for m in cfg["modes"] for tid in ids}
            cache = ReplyCache(root / "reply_cache", meta["run_fingerprint"], cfg, jobs, resume=True, inspect_only=True)
            try:
                summary = cache.summary()
                summary["stop_reason"] = cache.reason or checked(root / "execution.json").get("spending_stop")
                print(json.dumps(summary, indent=2))
            finally:
                cache.db.close()
            return
        if args.dataset is None:
            parser.error("--dataset is required for execution and resume")
        result = execute_run(args.dataset, args.execute or args.resume, resume=args.resume is not None)
    except (ValueError, OSError, sqlite3.Error, llm.BudgetExceeded) as exc:
        parser.error(str(exc))
    print(f"{result['run_id']} {result['status']} ({len(result['checkpoints'])} checkpoints)")


if __name__ == "__main__":
    main()
