# BioLoopBench evaluation results package

Everything from the preliminary evaluation runs in one archive: the scores,
every model's answers, the judge's decisions, the tasks with their reference
answers, and a small viewer.

**Team only.** The package contains the reference answers and the source
protocol text. Do not post it publicly or give it to a model being evaluated.

## Getting it

The archive is `bioloopbench-eval-results.tar.xz` in the team's Google Drive
folder "BioLoopBench evaluation results". Download it and unpack:

    tar -xf bioloopbench-eval-results.tar.xz
    cd bioloopbench-eval-results

On Windows, use 7-Zip or `tar -xf` in PowerShell.

## Where to start

1. `evaluation-results.md` — the write-up. The sections that matter most are
   "Main results" (the table for the poster), "Analysis" and "Asking questions".
2. The viewer, to look at individual tasks and what each model answered.

## The viewer

It needs Python 3.9 or later and no extra packages. Run it from inside the
unpacked folder:

    python view_results.py serve

Then open http://127.0.0.1:8000 in a browser. (`--port 8080` picks another
port; Ctrl-C stops it.) There are three kinds of page:

- **Scores** — one table per run with top-1, top-3, hard top-1 and step
  accuracy for each model and setting.
- **Tasks** — a grid of tasks against models. Each cell is the position of the
  model's first proposed fix that the judge matched to a reference fix: 1,
  2–3, 4 or later, ✗ for no match, `err` for no usable answer. You can filter
  by run, setting and topic, search, and show only tasks solved by no model or
  by every model. Hardest tasks come first.
- **Task page** (click a task id) — the opening the model saw, the reference
  fixes and their causes, the protocol text, then every model's answer with the
  judge's match beside each proposed fix, the step it named, its reasoning
  (click to expand) and, for ask runs, its questions and the lab's replies.

Two terminal commands print the same information:

    python view_results.py summary
    python view_results.py task <task id> --model luna --mode full_protocol

`--model` matches part of a model name; both options can be left off.

## What is in the folder

| Path | Contents |
|---|---|
| `evaluation-results.md` | the write-up |
| `view_results.py` | the viewer |
| `runs/main/<model>/` | the 300-task runs: `summary.json` (scores), `symptom_only.json` and `full_protocol.json` (one record per task) |
| `runs/ask-*/<model>/` | the 100-task ask experiments: `ask.json`, and `ask_diagnosis.json` labelling why each miss happened |
| `tasks/<task id>.json` | the task: `opening` (what the model sees), `fixes` (reference answers), `step_refs`, `technique`, `sampled_for_topic`, `symptom_solved`, and `protocol_view` (the protocol text given in the full-protocol and ask settings) |
| `analysis/report.json` | breakdowns by task difficulty, topic and task properties |
| `analysis/error_labels.json` | a label for each top-3 miss |
| `logs/` | job logs (counts and scores only) |
| `left_out.json` | runs included here but not in the write-up |

The four ask runs are `ask-strict` (the original gatekeeper),
`ask-zero-questions` (control: ask-mode prompt, no questions allowed),
`ask-relaxed` and `ask-balanced` (more forthcoming gatekeepers).

### Record format

Each entry in a run file is one task for one model:

    {"episode": {"task_id": ..., "mode": ..., "status": ...,
                 "rounds": [{"reasoning": ..., "action": {...}, "result": {...}}],
                 "final": {"fixes": [...], "step": ...}},
     "score":   {"matches": [...], "first_match_rank": ..., "top1": ..., "top3": ...,
                 "fixes_recovered": ..., "step_correct": ...}}

`final.fixes` is the model's ranked list of proposed fixes. `score.matches`
gives, for each one in order, the id of the reference fix the judge matched it
to, or `none`. An episode with `status` `error` has no `final` and counts as a
miss.

To load a run in Python:

    import json
    rows = json.load(open("runs/main/openrouter_openai_gpt-6-luna/full_protocol.json"))
    top1 = sum(r["score"]["top1"] for r in rows) / len(rows)

## Things to know before quoting numbers

- These are **unreviewed** runs: they did not go through the managed approval
  pathway, so treat the numbers as preliminary.
- Four runs are in the package but not in the write-up, and are greyed out in
  the viewer: `claude-sonnet-5.5` (provider content filter returned empty
  replies), `deepseek-v4.1-flash` (output limit), `grok-4.7` (stopped at its
  spending cap) and `Qwen3.8-27B` (about half its episodes did not complete).
- The miss labels in `analysis/` and `ask_diagnosis.json` were assigned by a
  model and have not been checked by a person.
- The judge is a model (`gpt-6.1-terra`); its matches are shown but not its
  reasoning.
- The raw reply caches are not included. Every model answer is already in the
  run files.

## Rebuilding the package

From the code repository, on the machine holding the results:

    python scripts/package_results.py --run generated/entry5k \
        --out generated/bioloopbench-eval-results \
        --ask strict=generated/entry5k-ask-screen \
        --ask zero-questions=generated/entry5k-ask-zero \
        --ask relaxed=generated/entry5k-ask-relaxed \
        --ask balanced=generated/entry5k-ask-balanced \
        --left-out sonnet,deepseek,grok,Qwen3.8

This writes the folder and a `.tar.gz` beside it. The viewer's code is
`scripts/view_results.py`.
