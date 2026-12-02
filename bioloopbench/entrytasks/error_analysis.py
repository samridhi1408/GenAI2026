"""Analyse the results of unreviewed evaluation runs.

Two parts. The first needs no model: accuracy by topic, by whether the task was
symptom-solved, and how many models solve each task. The second has a model read
every completed episode with no match in the top three, beside the reference
fixes and their causes, and assign one label from a fixed list (see
prompts.ERROR_ANALYSIS). Only counts are printed; per-episode labels go to
``<root>/analysis/error_labels.json``.

  python -m bioloopbench.entrytasks.error_analysis --run generated/entry5k \\
      --root generated/entry5k-evaluations --model openrouter:openai/gpt-6.2-sol --max-cost-usd 20
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..taskgen import llm
from ..taskgen.store import pmap, read_json, write_json
from . import prompts
from .preflight import prepare

MODES = ("symptom_only", "full_protocol")
LABELS = ("near_miss", "right_cause_other_fix", "right_step_other_cause", "other_specific", "generic", "implausible")


def _runs(root, n_tasks, skip):
    out = {}
    for path in sorted((Path(root) / "unreviewed").glob("*/summary.json")):
        s = read_json(path)
        if s.get("n_tasks") != n_tasks or any(m not in s["modes"] for m in MODES) or any(x in s["model"] for x in skip):
            continue
        out[s["model"]] = {m: {r["episode"]["task_id"]: r for r in read_json(path.parent / f"{m}.json")} for m in MODES}
    return out


def _rate(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None


def descriptive(runs, tasks):
    ids = list(tasks)
    report = {"models": list(runs), "n_tasks": len(ids)}
    for mode in MODES:
        hit = {t: sum(bool(rows[mode][t]["score"].get("top3")) for rows in runs.values()) for t in ids}
        by_topic = defaultdict(list)
        for t in ids:
            by_topic[tasks[t].get("sampled_for_topic", "?")].append(t)
        report[mode] = {
            "tasks_by_number_of_models_with_top3": dict(sorted(Counter(hit.values()).items())),
            "mean_top1_by_topic": {k: {"n": len(v), "top1": _rate(bool(rows[mode][t]["score"].get("top1")) for rows in runs.values() for t in v),
                                       "top3": _rate(bool(rows[mode][t]["score"].get("top3")) for rows in runs.values() for t in v)}
                                   for k, v in sorted(by_topic.items())},
            "mean_top1_by_symptom_solved": {str(flag): _rate(bool(rows[mode][t]["score"].get("top1")) for rows in runs.values()
                                                             for t in ids if bool(tasks[t].get("symptom_solved")) == flag) for flag in (True, False)},
            "mean_top1_by_n_reference_fixes": {str(n): {"n": sum(len(tasks[t]["fixes"]) == n for t in ids),
                                                        "top1": _rate(bool(rows[mode][t]["score"].get("top1")) for rows in runs.values()
                                                                      for t in ids if len(tasks[t]["fixes"]) == n)}
                                               for n in sorted({len(tasks[t]["fixes"]) for t in ids})},
        }
    return report


def label_misses(runs, tasks, model, workers):
    jobs = [(m, mode, t) for m, rows in runs.items() for mode in MODES for t, r in rows[mode].items()
            if r["episode"].get("status") == "completed" and not r["score"].get("top3")]

    def work(job):
        m, mode, t = job
        task, ep = tasks[t], runs[m][mode][t]["episode"]
        fixes = [{"fix": f["fix"], "cause": f.get("cause", "")} for f in task["fixes"]]
        prompt = prompts.ERROR_ANALYSIS.format(opening=task["opening"], fixes=json.dumps(fixes, ensure_ascii=False, indent=1),
                                               final=json.dumps(ep["final"]["fixes"], ensure_ascii=False, indent=1))
        r = llm.chat_json(model, prompt, tag=f"error_analysis:{m}:{mode}:{t}", max_tokens=4000,
                          validate=lambda r: [] if r.get("label") in LABELS else [f"label must be one of {list(LABELS)}"])
        return r["label"]

    labels = [{"model": j[0], "mode": j[1], "task_id": j[2], "label": "error" if isinstance(res, Exception) else res}
              for j, res in pmap(work, jobs, workers)]
    counts = defaultdict(Counter)
    for row in labels:
        counts[f"{row['model']} | {row['mode']}"][row["label"]] += 1
        counts[f"ALL | {row['mode']}"][row["label"]] += 1
    return labels, {k: dict(v.most_common()) for k, v in sorted(counts.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True, type=Path, help="evaluation output root holding unreviewed/<model>/")
    ap.add_argument("--task-ids", type=Path, default=Path("configs/eval_test300.json"))
    ap.add_argument("--model", help="analyst model; omit to print only the model-free part")
    ap.add_argument("--skip", default="", help="comma-separated substrings of solver names to leave out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-cost-usd", type=float)
    args = ap.parse_args(argv)
    cohort = prepare(Path(args.run).absolute(), None, None, args.task_ids, snapshot=True)
    tasks = {t: cohort.inputs[t][1] for t in cohort.ids}
    runs = _runs(args.root, len(tasks), [s for s in args.skip.split(",") if s])
    out = args.root / "analysis"
    report = {"descriptive": descriptive(runs, tasks)}
    if args.model:
        if not args.max_cost_usd or args.max_cost_usd <= 0:
            ap.error("--model requires a positive --max-cost-usd")
        llm.MAX_COST_USD = args.max_cost_usd
        llm.CACHE_DIR = out / "llm_cache"
        labels, report["miss_labels"] = label_misses(runs, tasks, args.model, args.workers)
        write_json(out / "error_labels.json", labels)
        report["analyst"] = args.model
        report["usage"] = llm.USAGE
    write_json(out / "report.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
