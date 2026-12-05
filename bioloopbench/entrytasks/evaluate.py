"""Prepare managed evaluations, or run an explicitly unreviewed evaluation.

Managed (reviewed) runs: --prepare-only, then bioloopbench.entrytasks.execution.

Unreviewed runs: --unreviewed sends the cohort straight to the named models. It
skips the deployment and protocol-view approvals of the managed pathway, allows
any provider (including OpenRouter and OpenAI-compatible local endpoints) and
allows ask mode. Results are labelled unreviewed and written outside the
dataset, under <dataset>-evaluations/unreviewed/<model>/.

  python -m bioloopbench.entrytasks.evaluate --unreviewed --run generated/entry5k \\
      --model openrouter:<id> --judge openrouter:<id> --gatekeeper openrouter:<id> \\
      --split test --max-cost-usd 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from ..taskgen import llm
from ..taskgen.store import pmap, read_json, write_json
from .agent import MODES, _run_episode, run_episode
from .judge import _score_episode, score_episode
from .pipeline import protocol_path


def summarise(rows):
    """Aggregate per-episode scores. Rates are over all tasks attempted, so an
    episode that errored or gave no answer counts as a miss."""
    n = len(rows)
    if not n:
        return {"n": 0}
    stepped = [r["step_correct"] for r in rows if r["step_correct"] is not None]
    hard = [r for r in rows if not r["symptom_solved"]]
    return {
        "n": n,
        "completed": sum(r["status"] == "completed" for r in rows),
        "top1": sum(r["top1"] for r in rows) / n,
        "top3": sum(r["top3"] for r in rows) / n,
        "top1_excluding_symptom_solved": sum(r["top1"] for r in hard) / len(hard) if hard else None,
        "n_excluding_symptom_solved": len(hard),
        "mean_questions_asked": sum(r["questions_asked"] for r in rows) / n,
        "step_accuracy": sum(stepped) / len(stepped) if stepped else None,
        "n_step_scored": len(stepped),
    }


def evaluate(run, model, modes, split, cfg, limit=None):
    active = [model, cfg["models"]["judge"]]
    if "ask" in modes:
        active.append(cfg["models"]["gatekeeper"])
    if any(not name.startswith("mock:") for name in active):
        raise ValueError("Live evaluation requires --prepare-only and managed execution")
    run = Path(run)
    tasks = [read_json(run / "private" / p.name) for p in sorted((run / "public").glob("*.json"))]
    tasks = [t for t in tasks if t["status"] == "accepted" and (split == "all" or t["split"] == split)][:limit]
    out_dir = run / "results" / re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    summary = {"model": model, "split": split, "modes": {}}
    for mode in modes:
        def work(t, mode=mode):
            protocol = protocol_path(run, t["pmcid"]).read_text()
            public = {k: t[k] for k in ("task_id", "split", "opening", "budget")}
            with tempfile.TemporaryDirectory() as facts:
                ep = run_episode(public, protocol, model, cfg["models"]["gatekeeper"], mode=mode,
                                 facts_dir=facts if mode == "ask" else None)
            return {"episode": ep, "score": score_episode(t, ep, cfg["models"]["judge"])}
        rows, records = [], []
        for t, res in pmap(work, tasks, cfg["workers"]):
            if isinstance(res, Exception):
                res = {"episode": {"task_id": t["task_id"], "status": "error", "error": type(res).__name__},
                       "score": {"top1": False, "top3": False, "questions_asked": 0, "step_correct": None}}
            records.append(res)
            rows.append({**res["score"], "status": res["episode"]["status"], "symptom_solved": t.get("symptom_solved", False)})
        write_json(out_dir / f"{mode}.json", records)
        summary["modes"][mode] = summarise(rows)
    write_json(out_dir / "summary.json", summary)
    return summary


def _component(model):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def evaluate_unreviewed(dataset, model, modes, split=None, limit=None, *, task_ids=None, judge=None,
                        gatekeeper=None, workers=None, output_root=None):
    """Run a cohort directly against the named models, without the managed
    pathway's approvals. Uses the same cohort validation and the same derived
    protocol views (troubleshooting sections and source identifiers removed) as
    a managed run. Replies are cached under the output directory, so repeating
    the command resumes. Every summary is marked ``unreviewed``."""
    from .preflight import digest_json, prepare
    from .run_state import code_state

    dataset = Path(dataset).absolute()
    cfg = read_json(dataset / "config.json")
    judge = judge or cfg["models"]["judge"]
    gatekeeper = gatekeeper or cfg["models"]["gatekeeper"]
    workers = workers or cfg["workers"]
    if not modes or set(modes) - set(MODES) or len(modes) != len(set(modes)):
        raise ValueError(f"modes must be distinct and among {MODES}")
    active = [model, judge] + ([gatekeeper] if "ask" in modes else [])
    stop = os.environ.get("GEMINI_KEY_STOP_AFTER", llm.GEMINI_KEY_STOP_AFTER)
    if any(m.startswith("gemini:") for m in active) and stop and time.strftime("%Y-%m-%d", time.gmtime()) > stop:
        raise ValueError("The Gemini key is past its stop date; name another --judge and --gatekeeper")
    cohort = prepare(dataset, split, limit, task_ids, snapshot=True)
    root = Path(output_root) if output_root else dataset.with_name(dataset.name + "-evaluations")
    out_dir = (root / "unreviewed" / _component(model)).absolute()
    if out_dir.is_relative_to(dataset):
        raise ValueError("Output directory must be outside the dataset")
    llm.CACHE_DIR = out_dir / "llm_cache"
    views = Counter()
    for tid in cohort.ids:
        view = cohort.views[tid]
        views["source:" + view["source"]] += 1
        for flag in ("ambiguous_heading", "own_title_present"):
            views[flag] += bool(view.get("diagnostics", {}).get(flag))
    summary = {"unreviewed": True, "model": model, "judge": judge, "gatekeeper": gatekeeper if "ask" in modes else None,
               "split": cohort.split, "selection": cohort.selection, "n_tasks": len(cohort.ids),
               "cohort_sha256": digest_json(cohort.ids), "protocol_views": dict(views),
               "code_commit": code_state()["commit"], "warnings": len(cohort.warnings), "modes": {}}
    if "ask" in modes:
        from .env import gatekeeper_style
        summary["ask_variant"] = {"gatekeeper_prompt": gatekeeper_style(),
                                  "budget_override": os.environ.get("BLB_ASK_BUDGET") or None}
    write_json(out_dir / "cohort.json", cohort.ids)
    for mode in modes:
        def work(tid, mode=mode):
            public, private, protocol = cohort.inputs[tid]
            with tempfile.TemporaryDirectory() as facts:
                ep = _run_episode(public, protocol, model, gatekeeper, mode=mode,
                                  facts_dir=facts if mode == "ask" else None)
            return {"episode": ep, "score": _score_episode(private, ep, judge, ask_json=llm.chat_json)}
        rows, records = [], []
        for tid, res in pmap(work, cohort.ids, workers):
            if isinstance(res, Exception):
                res = {"episode": {"task_id": tid, "status": "error", "error": type(res).__name__},
                       "score": {"top1": False, "top3": False, "questions_asked": 0, "step_correct": None}}
            records.append(res)
            rows.append({**res["score"], "status": res["episode"]["status"],
                         "symptom_solved": cohort.inputs[tid][1].get("symptom_solved", False)})
        write_json(out_dir / f"{mode}.json", records)
        summary["modes"][mode] = summarise(rows)
        summary["usage"] = llm.USAGE
        write_json(out_dir / "summary.json", summary)
    return summary, out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory produced by the pipeline")
    ap.add_argument("--model", required=True, help="provider:model_id of the agent to evaluate")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--split", choices=("test", "development", "all"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--prepare-only", action="store_true", help="validate and record a cohort without execution")
    ap.add_argument("--task-ids", type=Path, help="ordered JSON array of task IDs for preparation")
    ap.add_argument("--output-root", type=Path, help="parent directory for prepared runs")
    ap.add_argument("--eval-config", type=Path, help="evaluation settings to record for preparation")
    ap.add_argument("--require-clean", action="store_true", help="require clean Git state for preparation")
    ap.add_argument("--unreviewed", action="store_true",
                    help="run directly against the named models, skipping managed approvals; results are labelled unreviewed")
    ap.add_argument("--judge", help="with --unreviewed: provider:model_id of the judge (default: dataset config)")
    ap.add_argument("--gatekeeper", help="with --unreviewed: provider:model_id of the gatekeeper (default: dataset config)")
    ap.add_argument("--workers", type=int, help="with --unreviewed: parallel tasks (default: dataset config)")
    ap.add_argument("--max-cost-usd", type=float,
                    help="with --unreviewed: required spending limit; only providers that report cost (OpenRouter) count towards it")
    args = ap.parse_args(argv)
    modes = args.modes.split(",")
    if args.prepare_only and args.unreviewed:
        ap.error("--prepare-only and --unreviewed are different pathways; choose one")
    if args.prepare_only:
        from .run_state import prepare_run

        try:
            out = prepare_run(args.run, args.model, modes, args.split, args.limit, task_ids=args.task_ids,
                              output_root=args.output_root, eval_config=args.eval_config,
                              require_clean=args.require_clean)
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        print(json.dumps({"status": "prepared", "run_id": out.name, "directory": str(out)}))
        return
    if (args.judge or args.gatekeeper or args.workers or args.max_cost_usd is not None) and not args.unreviewed:
        ap.error("--judge, --gatekeeper, --workers and --max-cost-usd require --unreviewed")
    if args.unreviewed:
        if args.eval_config or args.require_clean:
            ap.error("--eval-config and --require-clean belong to --prepare-only")
        if args.max_cost_usd is None or args.max_cost_usd <= 0:
            ap.error("--unreviewed requires a positive --max-cost-usd")
        llm.MAX_COST_USD = args.max_cost_usd
        try:
            summary, out = evaluate_unreviewed(args.run, args.model, modes, args.split, args.limit,
                                               task_ids=args.task_ids, judge=args.judge, gatekeeper=args.gatekeeper,
                                               workers=args.workers, output_root=args.output_root)
        except (ValueError, OSError, llm.BudgetExceeded) as exc:
            ap.error(str(exc))
        print(json.dumps(summary["modes"], indent=2))
        print(f"UNREVIEWED results written to {out}", file=sys.stderr)
        print(f"reported spend this invocation: ${llm.total_cost():.2f}", file=sys.stderr)
        return
    if args.task_ids or args.output_root or args.eval_config or args.require_clean:
        ap.error("--task-ids, --output-root, --eval-config and --require-clean require --prepare-only or --unreviewed")
    if set(modes) - set(MODES):
        ap.error(f"modes must be among {MODES}")
    cfg = read_json(Path(args.run) / "config.json")
    if any(not name.startswith("mock:") for name in
           [args.model, cfg["models"]["judge"], *([cfg["models"]["gatekeeper"]] if "ask" in modes else [])]):
        ap.error("Live evaluation requires --prepare-only and managed execution, or --unreviewed")
    summary = evaluate(args.run, args.model, modes, args.split or "test", cfg, args.limit)
    print(json.dumps(summary, indent=2))
    print(f"spend this invocation: ${llm.total_cost():.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
