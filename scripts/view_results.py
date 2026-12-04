#!/usr/bin/env python3
"""Browse a packaged set of BioLoopBench evaluation results.

  python view_results.py serve            # open http://127.0.0.1:8000 in a browser
  python view_results.py summary          # score table in the terminal
  python view_results.py task <task id>   # one task: references and every model's answer

Reads the folder made by scripts/package_results.py (default: the folder this
file is in, otherwise pass --data). Needs only the Python standard library.

The pages show reference answers and source protocols. They are for the
project team, never for a model under evaluation.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

MODES = ("symptom_only", "full_protocol", "ask")
MODE_NAMES = {"symptom_only": "symptom only", "full_protocol": "full protocol", "ask": "ask"}
KIND = {"answer": "answered", "not_recorded": "not recorded", "refuse": "refused"}


def _read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def short(model):
    """'openrouter:openai/gpt-6-luna' -> 'gpt-6-luna'."""
    return model.split(":", 1)[-1].rsplit("/", 1)[-1]


class Data:
    """Everything in the package, loaded once. Rows are looked up as
    rows[run][model][mode][task_id]."""

    def __init__(self, root):
        self.root = Path(root)
        if not (self.root / "runs").is_dir():
            raise SystemExit(f"{self.root} has no runs/ folder; pass --data <package folder>")
        self.summaries, self.rows, self.diagnosis = {}, {}, {}
        for run_dir in sorted(p for p in (self.root / "runs").iterdir() if p.is_dir()):
            for model_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
                summary = _read(model_dir / "summary.json")
                if not summary:
                    continue
                run, model = run_dir.name, short(summary["model"])
                self.summaries.setdefault(run, {})[model] = summary
                for mode in MODES:
                    records = _read(model_dir / f"{mode}.json")
                    if records is not None:
                        self.rows.setdefault(run, {}).setdefault(model, {})[mode] = {
                            r["episode"]["task_id"]: r for r in records}
                labels = _read(model_dir / "ask_diagnosis.json")
                if labels:
                    self.diagnosis.setdefault(run, {})[model] = labels
        self.error_labels = {}
        for x in _read(self.root / "analysis" / "error_labels.json", []):
            self.error_labels[(short(x["model"]), x["mode"], x["task_id"])] = x["label"]
        self.left_out = set(_read(self.root / "left_out.json", []))
        self._tasks = {}

    def runs(self):
        return sorted(self.rows, key=lambda r: (r != "main", r))

    def task(self, tid):
        if tid not in self._tasks:
            self._tasks[tid] = _read(self.root / "tasks" / f"{tid}.json")
        return self._tasks[tid]

    def task_ids(self, run):
        ids = {tid for modes in self.rows.get(run, {}).values() for rows in modes.values() for tid in rows}
        return sorted(ids)


def outcome(row):
    """(text, css class) for one episode: the rank of the first matching fix."""
    if row is None:
        return "", "none"
    if row["episode"].get("status") == "error" or not row["episode"].get("final"):
        return "err", "err"
    rank = row["score"].get("first_match_rank")
    if rank is None:
        return "✗", "miss"
    return str(rank), "top1" if rank == 1 else "top3" if rank <= 3 else "late"


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def summary_rows(data, run):
    out = []
    for model, summary in data.summaries.get(run, {}).items():
        for mode in MODES:
            m = summary["modes"].get(mode)
            if m:
                out.append({"model": model, "mode": mode, "left_out": model in data.left_out, **m})
    return sorted(out, key=lambda r: (r["left_out"], MODES.index(r["mode"]), -(r.get("top1") or 0)))


# ---------------------------------------------------------------- terminal

def print_summary(data):
    for run in data.runs():
        print(f"\n== {run} ==")
        print(f"{'model':<34}{'setting':<15}{'done':>9}{'top-1':>7}{'top-3':>7}{'hard top-1':>12}{'step':>7}")
        for r in summary_rows(data, run):
            name = r["model"] + (" *" if r["left_out"] else "")
            print(f"{name:<34}{MODE_NAMES[r['mode']]:<15}{str(r.get('completed', '')) + '/' + str(r['n']):>9}"
                  f"{pct(r.get('top1')):>7}{pct(r.get('top3')):>7}"
                  f"{pct(r.get('top1_excluding_symptom_solved')):>12}{pct(r.get('step_accuracy')):>7}")
    if data.left_out:
        print("\n* left out of the write-up (incomplete or dropped run)")


def print_task(data, tid, model_filter=None, mode_filter=None):
    task = data.task(tid)
    if task is None:
        raise SystemExit(f"no task {tid} in {data.root / 'tasks'}")
    print(f"# {tid}  ({task.get('technique')}; topic {task.get('sampled_for_topic')}; "
          f"symptom-solved {task.get('symptom_solved')})\n")
    print("Opening shown to the model:\n  " + task["opening"].replace("\n", "\n  ") + "\n")
    print("Reference fixes:")
    for f in task["fixes"]:
        print(f"  [{f['id']}] {f['fix']}" + (f"\n        cause: {f['cause']}" if f.get("cause") else ""))
    print(f"Reference steps: {task.get('step_refs')}")
    for run in data.runs():
        for model, modes in data.rows[run].items():
            if model_filter and model_filter.lower() not in model.lower():
                continue
            for mode, rows in modes.items():
                row = rows.get(tid)
                if row is None or (mode_filter and mode != mode_filter):
                    continue
                print(f"\n--- {run} / {model} / {MODE_NAMES[mode]} — first match: {outcome(row)[0]}")
                ep = row["episode"]
                for rnd in ep.get("rounds", []):
                    act = rnd.get("action") or {}
                    if act.get("type") == "ask":
                        res = rnd.get("result") or {}
                        print(f"  Q: {act.get('question')}\n  A ({KIND.get(res.get('kind'), res.get('kind'))}): {res.get('answer', '')}")
                final = ep.get("final")
                if not final:
                    print(f"  no answer (status {ep.get('status')}, {ep.get('error', '')})")
                    continue
                matches = row["score"].get("matches") or []
                for i, fix in enumerate(final.get("fixes", [])):
                    print(f"  {i + 1}. {fix}\n     judge: {matches[i] if i < len(matches) else '—'}")
                print(f"  step named: {final.get('step')} (correct: {row['score'].get('step_correct')})")


# ---------------------------------------------------------------- web pages

CSS = """
body{font:15px/1.5 system-ui,sans-serif;margin:0;color:#1c1c1c;background:#fafafa}
header{background:#22303f;color:#fff;padding:10px 20px}header a{color:#fff;margin-right:18px;text-decoration:none}
main{padding:16px 20px;max-width:1200px;margin:auto}
table{border-collapse:collapse;margin:8px 0 24px;background:#fff}th,td{border:1px solid #d5d8dc;padding:4px 9px;text-align:left}
th{background:#eef0f2;position:sticky;top:0}td.n{text-align:right;font-variant-numeric:tabular-nums}
.top1{background:#b7e4c0}.top3{background:#e3f2c4}.late{background:#fbe8b2}.miss{background:#f6c6c2}.err{background:#d6d6d6}.none{background:#fff}
td.c{text-align:center;min-width:28px}.box{background:#fff;border:1px solid #d5d8dc;border-radius:6px;padding:10px 14px;margin:10px 0}
.tag{display:inline-block;border-radius:10px;padding:0 8px;font-size:12px;background:#e4e8ee;margin-left:6px}
.pre{white-space:pre-wrap}details{margin:6px 0}summary{cursor:pointer;color:#33506e}
.q{border-left:3px solid #7d9cc0;padding-left:10px;margin:8px 0}.dim{color:#666}.out{opacity:.55}
form.f input,form.f select{margin-right:10px;padding:3px}h2{margin-top:28px}
"""


def esc(x):
    return html.escape("" if x is None else str(x))


def page(title, body):
    return (f"<!doctype html><meta charset=utf-8><title>{esc(title)}</title><style>{CSS}</style>"
            "<header><a href='/'><b>BioLoopBench results</b></a><a href='/'>Scores</a><a href='/tasks'>Tasks</a>"
            "<span class=dim style='color:#b8c4d0'>team only: contains reference answers</span></header>"
            f"<main>{body}</main>")


def page_index(data):
    body = ["<h1>Scores</h1><p>Percentages over all tasks in the run; an episode with no usable answer counts as a miss. "
            "<i>Hard top-1</i> leaves out tasks a model can solve from the symptom alone. "
            "Greyed rows were left out of the write-up (incomplete or dropped runs).</p>"]
    for run in data.runs():
        body.append(f"<h2>{esc(run)}</h2><table><tr><th>Model<th>Setting<th>Completed<th>Top-1<th>Top-3"
                    "<th>Hard top-1<th>Step<th>Questions<th></tr>")
        for r in summary_rows(data, run):
            link = f"/tasks?run={quote(run)}&mode={r['mode']}"
            body.append(
                f"<tr class='{'out' if r['left_out'] else ''}'><td>{esc(r['model'])}<td>{MODE_NAMES[r['mode']]}"
                f"<td class=n>{esc(r.get('completed'))}/{esc(r['n'])}<td class=n>{pct(r.get('top1'))}"
                f"<td class=n>{pct(r.get('top3'))}<td class=n>{pct(r.get('top1_excluding_symptom_solved'))}"
                f"<td class=n>{pct(r.get('step_accuracy'))}<td class=n>{esc(r.get('mean_questions_asked') if r['mode'] == 'ask' else '')}"
                f"<td><a href='{link}'>tasks</a></tr>")
        body.append("</table>")
    return page("Scores", "".join(body))


def page_tasks(data, query):
    run = query.get("run", ["main"])[0]
    if run not in data.rows:
        run = data.runs()[0]
    modes = sorted({m for v in data.rows[run].values() for m in v}, key=MODES.index)
    mode = query.get("mode", [modes[-1]])[0]
    if mode not in modes:
        mode = modes[-1]
    topic, text, show = (query.get(k, [""])[0] for k in ("topic", "q", "show"))
    models = [m for m, v in data.rows[run].items() if mode in v]
    models.sort(key=lambda m: (m in data.left_out, -(data.summaries[run][m]["modes"][mode].get("top1") or 0)))
    counted = [m for m in models if m not in data.left_out] or models
    tasks, topics = [], set()
    for tid in data.task_ids(run):
        t = data.task(tid) or {}
        topics.add(t.get("sampled_for_topic") or "")
        solved = sum(bool(data.rows[run][m][mode].get(tid, {}).get("score", {}).get("top3")) for m in counted)
        if topic and t.get("sampled_for_topic") != topic:
            continue
        if text and text.lower() not in (tid + " " + str(t.get("technique")) + " " + str(t.get("opening"))).lower():
            continue
        if (show == "none" and solved) or (show == "all" and solved < len(counted)):
            continue
        tasks.append((solved, tid, t))
    tasks.sort(key=lambda x: (x[0], x[1]))

    def options(values, current, names=None):
        return "".join(f"<option value='{esc(v)}'{' selected' if v == current else ''}>{esc((names or {}).get(v, v) or 'any')}</option>"
                       for v in values)
    body = [f"<h1>Tasks</h1><form class=f>Run <select name=run>{options(data.runs(), run)}</select>"
            f"Setting <select name=mode>{options(modes, mode, MODE_NAMES)}</select>"
            f"Topic <select name=topic>{options([''] + sorted(topics - {''}), topic)}</select>"
            f"Show <select name=show>{options(['', 'none', 'all'], show, {'': 'all tasks', 'none': 'solved by no model', 'all': 'solved by every model'})}</select>"
            f"Search <input name=q value='{esc(text)}'><button>Apply</button></form>"
            f"<p>{len(tasks)} tasks, hardest first. Each cell is the rank of the model's first proposal that the judge "
            "matched to a reference fix: <span class='top1 tag'>1</span><span class='top3 tag'>2–3</span>"
            "<span class='late tag'>4+</span><span class='miss tag'>✗ none</span><span class='err tag'>err = no usable answer</span></p>"
            "<table><tr><th>Task<th>Technique<th>Topic<th>Solved"]
    body += [f"<th class='{'out' if m in data.left_out else ''}' title='{esc(m)}'>{esc(m[:14])}" for m in models]
    body.append("</tr>")
    for solved, tid, t in tasks:
        flag = "<span class=tag title='solvable from the symptom alone'>easy</span>" if t.get("symptom_solved") else ""
        body.append(f"<tr><td><a href='/task/{quote(tid)}'>{esc(tid)}</a>{flag}<td>{esc(t.get('technique'))}"
                    f"<td>{esc(t.get('sampled_for_topic'))}<td class=n>{solved}/{len(counted)}")
        for m in models:
            label, cls = outcome(data.rows[run][m][mode].get(tid))
            body.append(f"<td class='c {cls}'>{label}")
        body.append("</tr>")
    body.append("</table>")
    return page("Tasks", "".join(body))


def episode_html(data, run, model, mode, tid, row):
    ep, score = row["episode"], row.get("score") or {}
    label, cls = outcome(row)
    head = (f"<b>{esc(model)}</b> · {MODE_NAMES[mode]} <span class='tag {cls}'>first match: {label}</span>")
    analysis = data.error_labels.get((model, mode, tid)) if run == "main" else None
    if analysis:
        head += f"<span class=tag>miss type: {esc(analysis)}</span>"
    diag = data.diagnosis.get(run, {}).get(model, {}).get(tid)
    if diag:
        text = diag if isinstance(diag, str) else "; ".join(f"{k}: {v}" for k, v in diag.items()) if isinstance(diag, dict) else str(diag)
        head += f"<span class=tag>ask diagnosis: {esc(text)}</span>"
    out = [f"<div class=box>{head}"]
    for i, rnd in enumerate(ep.get("rounds", []), 1):
        act = rnd.get("action") or {}
        if rnd.get("reasoning"):
            out.append(f"<details><summary>Reasoning (round {i})</summary><div class=pre>{esc(rnd['reasoning'])}</div></details>")
        if act.get("type") == "ask":
            res = rnd.get("result") or {}
            out.append(f"<div class=q><b>Q{i}.</b> {esc(act.get('question'))}<br><b>Lab "
                       f"({esc(KIND.get(res.get('kind'), res.get('kind')))}):</b> {esc(res.get('answer'))}</div>")
    final = ep.get("final")
    if not final:
        out.append(f"<p class=dim>No usable answer (status: {esc(ep.get('status'))} {esc(ep.get('error'))}).</p></div>")
        return "".join(out)
    matches = score.get("matches") or []
    out.append("<ol>")
    for i, fix in enumerate(final.get("fixes") or []):
        m = matches[i] if i < len(matches) else None
        tag = "" if m is None else f"<span class='tag {'miss' if m == 'none' else 'top1'}'>judge: {esc(m)}</span>"
        out.append(f"<li>{esc(fix)}{tag}")
    out.append("</ol>")
    if final.get("step") not in (None, ""):
        out.append(f"<p>Step named: <b>{esc(final['step'])}</b> <span class=dim>(correct: {esc(score.get('step_correct'))})</span></p>")
    out.append("</div>")
    return "".join(out)


def page_task(data, tid):
    task = data.task(tid)
    if task is None:
        return None
    body = [f"<h1>{esc(tid)}</h1><p>{esc(task.get('technique'))} · topic {esc(task.get('sampled_for_topic'))} · "
            f"solvable from the symptom alone: {esc(task.get('symptom_solved'))} · question budget {esc(task.get('budget'))}<br>"
            f"<span class=dim>Source: {esc(task.get('article_title'))} ({esc(task.get('pmcid'))}, {esc(task.get('date'))})</span></p>"
            f"<h2>Opening shown to the model</h2><div class='box pre'>{esc(task.get('opening'))}</div>"
            "<h2>Reference fixes (hidden from the model)</h2><div class=box><ul>"]
    for f in task.get("fixes", []):
        cause = f"<br><span class=dim>Cause: {esc(f['cause'])}</span>" if f.get("cause") else ""
        body.append(f"<li><b>{esc(f.get('id'))}</b> {esc(f.get('fix'))}{cause}")
    body.append(f"</ul>Reference steps: {esc(task.get('step_refs'))}</div>")
    if task.get("protocol_view"):
        body.append("<details><summary>Protocol text given in the full-protocol and ask settings</summary>"
                    f"<div class='box pre'>{esc(task['protocol_view'])}</div></details>")
    for run in data.runs():
        blocks = []
        modes = sorted({m for v in data.rows[run].values() for m in v}, key=MODES.index)
        for mode in modes:
            for model, by_mode in data.rows[run].items():
                row = by_mode.get(mode, {}).get(tid)
                if row is not None:
                    blocks.append(episode_html(data, run, model, mode, tid, row))
        if blocks:
            body.append(f"<h2>Run: {esc(run)}</h2>" + "".join(blocks))
    return page(tid, "".join(body))


def render(data, url):
    """HTML for a request path, or None when there is no such page."""
    parsed = urlparse(url)
    if parsed.path == "/":
        return page_index(data)
    if parsed.path == "/tasks":
        return page_tasks(data, parse_qs(parsed.query))
    if parsed.path.startswith("/task/"):
        tid = unquote(parsed.path[len("/task/"):])
        if tid.replace("_", "").replace("-", "").isalnum():
            return page_task(data, tid)
    return None


def serve(data, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = render(data, self.path)
            self.send_response(200 if body else 404)
            payload = (body or page("Not found", "<p>No such page.</p>")).encode()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Serving {data.root} at http://127.0.0.1:{port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent, help="package folder (holds runs/ and tasks/)")
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="browse in a web browser")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("summary", help="print the score tables")
    t = sub.add_parser("task", help="print one task with every model's answer")
    t.add_argument("task_id")
    t.add_argument("--model", help="only models whose name contains this")
    t.add_argument("--mode", choices=MODES)
    args = ap.parse_args(argv)
    data = Data(args.data)
    if args.command == "serve":
        serve(data, args.port)
    elif args.command == "summary":
        print_summary(data)
    else:
        print_task(data, args.task_id, args.model, args.mode)


if __name__ == "__main__":
    sys.exit(main())
