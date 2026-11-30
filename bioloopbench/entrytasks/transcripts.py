"""Compile evaluation episodes into a Markdown file for a person to read.

  python -m bioloopbench.entrytasks.transcripts --run generated/pilot1 --model gemini:gemini-3.8-flash --n 8

For each chosen task the file shows the opening, the reference fixes, the full
ask-mode conversation with the gatekeeper, the agent's final answer with the
judge's matches, and the same agent's symptom-only and full-protocol answers
for comparison. Tasks where asking did worse than not asking come first.

The file contains reference answers: it is for reviewers, never for an
evaluated agent. Only counts are printed to the terminal.
"""

from __future__ import annotations

from hashlib import sha256
import argparse
import re
from pathlib import Path

from ..taskgen.store import read_json
from ..validate import parse_json
from .execution_store import atomic_writer, exclusive
from .finalize import expected_results, verify_publication
from .preflight import identifier

KIND = {"answer": "answered", "not_recorded": "not recorded", "refuse": "refused"}


def _rank(row):
    if not row["episode"].get("final"):
        return "no final answer"
    score = row.get("score")
    if score is None or not score.get("matches"):
        return "no judge score"
    r = score.get("first_match_rank")
    return f"first match at rank {r}" if r else "no match"


def _answer(lines, title, row):
    lines.append(f"### {title} — {_rank(row)}")
    if row["episode"].get("mode") != "ask":
        for i, turn in enumerate(row["episode"].get("rounds", []), 1):
            if turn.get("reasoning"):
                lines.append(f"_Agent reasoning (round {i}):_ {turn['reasoning']}")
    if row.get("failure_stage"):
        lines.append(f"Recorded {row['outcome']} at {row['failure_stage']} ({row['error_type']}).")
    step = row.get("step_evaluation")
    if step is not None:
        if step["reference_labels"] is None:
            verdict = "reference-step metadata unavailable"
        elif not step["reference_labels"]:
            verdict = "no reference step"
        elif step["prediction_status"] != "valid":
            verdict = step["prediction_status"] + " prediction"
        elif step["correct"] is None:
            verdict = "unresolved reference label"
        else:
            verdict = "correct" if step["correct"] else "incorrect"
        lines.append(f"Corrected step assessment: {verdict}.")
    final = row["episode"].get("final")
    if not final:
        lines.append(f"_No answer (status: {row['episode'].get('status')})._\n")
        return
    score = row.get("score") or {}
    matches = score.get("matches") or []
    for i, fix in enumerate(final["fixes"]):
        lines.append(f"{i + 1}. {fix}")
        if i < len(matches):
            lines.append(f"   → judge: **{matches[i]}**")
            if row.get("judge_decisions") and row["judge_decisions"][i]["rationale"]:
                lines.append(f"   Judge rationale: {row['judge_decisions'][i]['rationale']}")
    if final.get("step") not in (None, ""):
        lines.append(f"\nStep named: `{final['step']}`")
        if score.get("step_correct") is not None:
            lines.append(f"Historical step correct: {score['step_correct']}")
    lines.append("")


def category(rows):
    """Order tasks so the most informative comparisons come first."""
    if not {"ask", "symptom_only"} <= rows.keys():
        return 4, "comparison mode unavailable"
    if any(not rows[m]["episode"].get("final") or not (rows[m]["score"] or {}).get("matches")
           for m in ("ask", "symptom_only")):
        return 4, "comparison lacks a judged answer"
    ask, sym = rows["ask"]["score"], rows["symptom_only"]["score"]
    a, s = ask.get("first_match_rank"), sym.get("first_match_rank")
    if s and (not a or a > s):
        return 0, "asking did worse than symptom only"
    if not a and not s:
        return 1, "missed in both"
    if a and (not s or a < s):
        return 2, "asking did better than symptom only"
    return 3, "same rank in both"


def compile_transcripts(run, model, n):
    run = Path(run)
    component = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    res = run / "results" / component
    if (run / "run.json").exists() or component in ("", ".", "..") or not res.is_dir():
        raise ValueError("Expected a legacy dataset and model; use --finalized-run for managed runs")
    by_mode = {}
    for mode in ("ask", "symptom_only", "full_protocol"):
        for row in read_json(res / f"{mode}.json", []):
            if "run_fingerprint" in row:
                raise ValueError("Managed rows require --finalized-run")
            tid = row["episode"]["task_id"]
            if not identifier(tid):
                raise ValueError("Invalid legacy task ID")
            by_mode.setdefault(tid, {})[mode] = row
    return render(res / "ask_transcripts.md", model, n, by_mode, lambda tid: read_json(run / "private" / f"{tid}.json"),
                  f"Legacy run `{run}`. Provenance unverified; no completion manifest or artifact hash checks.")


def finalized_transcripts(run, n, dataset=None):
    root = Path(run).resolve()
    with exclusive(root):
        meta, artifacts, expected = expected_results(root)
        verify_publication(root / "results", artifacts, expected)
        by_mode = {}
        for mode in expected["modes"]:
            for row in artifacts[mode + ".json"]:
                by_mode.setdefault(row["task_id"], {})[mode] = row

        def reference(tid):
            if dataset is None:
                return None
            name = f"private/{tid}.json"
            data = (Path(dataset) / name).read_bytes()
            if sha256(data).hexdigest() != meta["input_file_sha256"].get(name):
                raise ValueError(f"Private reference differs from frozen dataset: {tid}")
            return parse_json(data)

        return render(root / "ask_transcripts.md", artifacts["summary.json"]["model"], n, by_mode, reference,
                      f"Verified finalized run `{root.name}`. Fingerprint `{expected['run_fingerprint']}`.")


def render(out, model, n, by_mode, reference, provenance):
    tasks = sorted((category(rows), tid) for tid, rows in by_mode.items())
    # Take from each category in turn, worst-for-asking first, so the file is a mix.
    groups = {}
    for (order, label), tid in tasks:
        groups.setdefault((order, label), []).append(tid)
    chosen = []
    while len(chosen) < n and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(chosen) < n:
                chosen.append((key, groups[key].pop(0)))
            if key[0] == 0 and groups[key] and len(chosen) < n:  # two of these per round
                chosen.append((key, groups[key].pop(0)))
    chosen.sort()

    lines = [f"# Evaluation transcripts: {model}", "",
             f"{provenance} {len(chosen)} of {len(tasks)} tasks. **Private reviewer material.**", "",
             "| Task | Group | Ask | Symptom only | Full protocol | Questions |", "|---|---|---|---|---|---|"]
    for (_, label), tid in chosen:
        r = by_mode[tid]
        cell = lambda m: _rank(r[m]) if m in r else "—"
        lines.append(f"| {tid} | {label} | {cell('ask')} | {cell('symptom_only')} | {cell('full_protocol')} | "
                     f"{r.get('ask', {}).get('episode', {}).get('questions_asked', '—')} |")
    for (_, label), tid in chosen:
        r = by_mode[tid]
        task = reference(tid)
        lines += ["", "---", "", f"## {tid} — {label}", ""]
        if task is not None:
            lines += [f"Technique: {task.get('technique')} · symptom-solved flag: {task.get('symptom_solved')} · "
                      f"step references: {task.get('step_refs')}", "", "### Opening shown to the agent", "",
                      "> " + task["opening"].replace("\n", "\n> "), "", "### Reference fixes (hidden from the agent)", ""]
            for f in task["fixes"]:
                lines.append(f"- **{f['id']}**: {f['fix']}" + (f"  \n  Cause: {f['cause']}" if f.get("cause") else ""))
        if "ask" in r:
            lines += ["", "### Ask-mode conversation", ""]
        for i, rnd in enumerate(r.get("ask", {}).get("episode", {}).get("rounds", []), 1):
            act = rnd["action"]
            if rnd.get("reasoning"):
                lines.append(f"_Agent reasoning (round {i}):_ {rnd['reasoning']}\n")
            if act["type"] == "ask":
                result = rnd.get("result", {})
                if not result:
                    lines += [f"**Q{i}.** {act['question']}", "", "_No lab response recorded._", ""]
                    continue
                used = "" if result.get("consumed", True) else ", did not use up a question"
                lines += [f"**Q{i}.** {act['question']}", "",
                          f"**Lab ({KIND.get(result.get('kind'), result.get('kind'))}{used}):** {result.get('answer', '')}", ""]
        if "ask" in r:
            _answer(lines, "Final answer after asking", r["ask"])
        if "symptom_only" in r:
            _answer(lines, "Answer from the symptom alone", r["symptom_only"])
        if "full_protocol" in r:
            _answer(lines, "Answer with the full protocol", r["full_protocol"])
    with atomic_writer(out) as stream:
        stream.write("\n".join(lines) + "\n")
    counts = {}
    for (_, label), _tid in chosen:
        counts[label] = counts.get(label, 0) + 1
    return out, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="legacy dataset directory")
    source.add_argument("--finalized-run", help="verified evaluation run directory")
    ap.add_argument("--model", help="legacy evaluated model")
    ap.add_argument("--dataset", help="optional original dataset for verified opening and reference fixes")
    ap.add_argument("--n", type=int, default=8, help="number of tasks to include")
    args = ap.parse_args(argv)
    if args.n < 0 or (args.run and (not args.model or args.dataset)) or (args.finalized_run and args.model):
        ap.error("Use --run with --model or --finalized-run with optional --dataset, and a nonnegative --n")
    try:
        if args.finalized_run:
            out, counts = finalized_transcripts(args.finalized_run, args.n, args.dataset)
        else:
            out, counts = compile_transcripts(args.run, args.model, args.n)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        ap.error(str(exc))
    print(f"wrote {out} ({out.stat().st_size} bytes): {counts}")


if __name__ == "__main__":
    main()
