"""Prepare managed evaluations or exercise legacy aggregation with scripted fixtures."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from ..taskgen import llm
from ..taskgen.store import pmap, read_json, write_json
from .agent import MODES, run_episode
from .judge import score_episode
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
    args = ap.parse_args(argv)
    modes = args.modes.split(",")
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
    if args.task_ids or args.output_root or args.eval_config or args.require_clean:
        ap.error("--task-ids, --output-root, --eval-config and --require-clean require --prepare-only")
    if set(modes) - set(MODES):
        ap.error(f"modes must be among {MODES}")
    cfg = read_json(Path(args.run) / "config.json")
    if any(not name.startswith("mock:") for name in
           [args.model, cfg["models"]["judge"], *([cfg["models"]["gatekeeper"]] if "ask" in modes else [])]):
        ap.error("Live evaluation requires --prepare-only and managed execution")
    summary = evaluate(args.run, args.model, modes, args.split or "test", cfg, args.limit)
    print(json.dumps(summary, indent=2))
    print(f"spend this invocation: ${llm.total_cost():.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
