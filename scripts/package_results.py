#!/usr/bin/env python3
"""Collect unreviewed evaluation results into one folder and archive to share.

  python scripts/package_results.py --run generated/entry5k \\
      --out generated/bioloopbench-eval-results \\
      --ask strict=generated/entry5k-ask-screen --ask zero-questions=generated/entry5k-ask-zero \\
      --left-out sonnet,deepseek,grok,Qwen3.8

The folder holds, with the viewer (view_results.py) beside them:

  runs/main/<model>/        summary.json and one file of episodes per setting
  runs/ask-<name>/<model>/  ask experiments, with ask_diagnosis.json where present
  tasks/<task id>.json      the private task record plus `protocol_view`, the
                            protocol text the model was given
  analysis/                 error analysis report and per-episode labels
  logs/                     job logs (counts and scores only)

Reply caches (llm_cache/) are left out: they are large and the episode files
already hold every model answer. Only counts are printed.

The package contains reference answers. Share it with the team only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

EPISODE_FILES = ("summary.json", "cohort.json", "symptom_only.json", "full_protocol.json", "ask.json", "ask_diagnosis.json")

README = """# BioLoopBench evaluation results (preliminary, unreviewed runs)

Team only: this folder contains the reference answers and source protocol text.

Start with `evaluation-results.md` (tables and analysis). To look at individual
tasks and model answers:

    python view_results.py serve      # then open http://127.0.0.1:8000
    python view_results.py summary
    python view_results.py task <task id> --model luna

Python 3.9 or later, no packages needed.

## Contents

- `runs/main/<model>/` — the 300-task runs. `summary.json` has the scores;
  `symptom_only.json` and `full_protocol.json` hold one record per task with the
  model's reasoning, proposed fixes, the step it named and the judge's matches.
- `runs/ask-*/<model>/` — the 100-task ask experiments (`ask.json` has the
  questions and the gatekeeper's replies; `ask_diagnosis.json` labels the misses).
- `tasks/<task id>.json` — the task: `opening` (what the model sees), `fixes`
  (reference answers), `step_refs`, and `protocol_view` (the protocol text given
  in the full-protocol and ask settings).
- `analysis/` — `report.json` (breakdowns) and `error_labels.json` (a label for
  each miss, assigned by a model and not checked by a person).
- `logs/` — job logs.
- `left_out.json` — runs that are in the package but not in the write-up
  (dropped or incomplete). The viewer greys them out.

A record looks like `{"episode": {...}, "score": {...}}`. `score.matches` lists,
for each proposed fix in order, the reference fix the judge matched it to or
`none`; `first_match_rank` is the position of the first match.
"""


def copy_models(src, dst):
    n = 0
    for model_dir in sorted(p for p in (Path(src) / "unreviewed").iterdir() if p.is_dir()):
        files = [model_dir / f for f in EPISODE_FILES if (model_dir / f).is_file()]
        if not (model_dir / "summary.json").is_file():
            continue
        (dst / model_dir.name).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dst / model_dir.name / f.name)
        n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="dataset directory, for example generated/entry5k")
    ap.add_argument("--results", type=Path, help="main results root (default: <run>-evaluations)")
    ap.add_argument("--ask", action="append", default=[], metavar="NAME=DIR", help="an ask experiment root; repeatable")
    ap.add_argument("--left-out", default="", help="comma-separated parts of model names not in the write-up")
    ap.add_argument("--out", type=Path, required=True, help="package folder to create; <out>.tar.gz is written beside it")
    args = ap.parse_args(argv)

    from bioloopbench.entrytasks.preflight import prepare

    results = args.results or args.run.with_name(args.run.name + "-evaluations")
    out = args.out
    if out.exists():
        ap.error(f"{out} already exists; remove it or choose another --out")
    counts = {"main": copy_models(results, out / "runs" / "main")}
    for spec in args.ask:
        name, _, src = spec.partition("=")
        if not src:
            ap.error("--ask takes NAME=DIR")
        counts[f"ask-{name}"] = copy_models(src, out / "runs" / f"ask-{name}")

    ids, left_out = set(), set()
    parts = [p for p in args.left_out.split(",") if p]
    for summary in out.glob("runs/*/*/summary.json"):
        model = json.loads(summary.read_text())["model"]
        if any(p.lower() in model.lower() for p in parts):
            left_out.add(model.split(":", 1)[-1].rsplit("/", 1)[-1])
        ids.update(json.loads((summary.parent / "cohort.json").read_text()))
    (out / "left_out.json").write_text(json.dumps(sorted(left_out), indent=1))

    # The same derived protocol text an evaluation run gives the model.
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(sorted(ids), f)
    cohort = prepare(args.run, task_ids=Path(f.name), snapshot=True)
    Path(f.name).unlink()
    (out / "tasks").mkdir()
    for tid in cohort.ids:
        _public, private, protocol = cohort.inputs[tid]
        (out / "tasks" / f"{tid}.json").write_text(json.dumps({**private, "protocol_view": protocol}, indent=1, ensure_ascii=False))
    counts["tasks"] = len(cohort.ids)

    for name in ("report.json", "error_labels.json"):
        if (results / "analysis" / name).is_file():
            (out / "analysis").mkdir(exist_ok=True)
            shutil.copy2(results / "analysis" / name, out / "analysis" / name)
    if (results / "logs").is_dir():
        shutil.copytree(results / "logs", out / "logs")
    shutil.copy2(REPO / "scripts" / "view_results.py", out / "view_results.py")
    if (REPO / "docs" / "evaluation-results.md").is_file():
        shutil.copy2(REPO / "docs" / "evaluation-results.md", out / "evaluation-results.md")
    (out / "README.md").write_text(README)

    archive = out.with_name(out.name + ".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out, arcname=out.name)
    counts["files"] = sum(1 for p in out.rglob("*") if p.is_file())
    counts["archive_mb"] = round(archive.stat().st_size / 1e6, 1)
    print(json.dumps(counts))
    print(f"wrote {out} and {archive}", file=sys.stderr)


if __name__ == "__main__":
    main()
