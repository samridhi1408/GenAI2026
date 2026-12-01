"""Label why ask-mode episodes missed, using a model as the reader.

For every ask episode with no proposed fix in the top three, a model reads the
transcript beside the reference fixes and returns one label from a fixed list
(see prompts.ASK_DIAGNOSE). Only label counts are printed; per-task labels go to
``ask_diagnosis.json`` beside the results.

  python -m bioloopbench.entrytasks.ask_diagnose --run generated/entry5k \\
      --results <output root>/unreviewed/<model> --model openrouter:openai/gpt-6.1-terra \\
      [--baseline <other results dir with symptom_only.json>] --max-cost-usd 3
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ..taskgen import llm
from ..taskgen.store import pmap, read_json, write_json
from . import prompts
from .preflight import prepare

LABELS = ("ruled_out", "blocked", "off_target", "ignored", "near_miss", "other")


def _rounds(episode):
    out = []
    for r in episode.get("rounds", []):
        if r["action"].get("type") == "ask" and "result" in r:
            out.append(f"Q: {r['action']['question']}\nLab ({r['result']['kind']}): {r['result']['answer']}")
    return "\n\n".join(out) or "(no questions were asked)"


def diagnose(dataset, results, model, baseline=None, workers=8):
    results = Path(results)
    rows = {r["episode"]["task_id"]: r for r in read_json(results / "ask.json")}
    missed = [t for t, r in rows.items() if r["episode"].get("status") == "completed" and not r["score"].get("top3")]
    cohort = prepare(Path(dataset).absolute(), None, None, results / "cohort.json", snapshot=True)
    llm.CACHE_DIR = results / "llm_cache"

    def work(tid):
        private, ep = cohort.inputs[tid][1], rows[tid]["episode"]
        prompt = prompts.ASK_DIAGNOSE.format(opening=private["opening"], fixes=json.dumps(private["fixes"], ensure_ascii=False, indent=1),
                                             rounds=_rounds(ep), final=json.dumps(ep["final"]["fixes"], ensure_ascii=False, indent=1))
        r = llm.chat_json(model, prompt, tag=f"ask_diagnose:{tid}", max_tokens=2000,
                          validate=lambda r: [] if r.get("label") in LABELS else [f"label must be one of {list(LABELS)}"])
        return r["label"]

    labels = {tid: ("error" if isinstance(res, Exception) else res) for tid, res in pmap(work, missed, workers)}
    write_json(results / "ask_diagnosis.json", labels)
    report = {"n_ask_episodes": len(rows), "n_missed": len(missed), "labels": dict(Counter(labels.values()).most_common())}
    if baseline:
        base = {r["episode"]["task_id"]: bool(r["score"].get("top3")) for r in read_json(Path(baseline) / "symptom_only.json")}
        report["labels_where_symptom_only_hit"] = dict(Counter(l for t, l in labels.items() if base.get(t)).most_common())
        report["labels_where_symptom_only_missed"] = dict(Counter(l for t, l in labels.items() if not base.get(t)).most_common())
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-cost-usd", type=float, required=True)
    args = ap.parse_args(argv)
    llm.MAX_COST_USD = args.max_cost_usd
    print(json.dumps(diagnose(args.run, args.results, args.model, args.baseline, args.workers), indent=1))


if __name__ == "__main__":
    main()
