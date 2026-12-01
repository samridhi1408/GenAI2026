"""The interactive environment: a gatekeeper answers questions about how the
experiment was carried out, from the protocol text alone.

The gatekeeper receives the supplied protocol view. Managed execution replays
facts only within the current episode. Successful answers remain generated text.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from ..taskgen.grounding import normalise
from ..taskgen.llm import chat_json
from ..taskgen.store import read_json, write_json
from . import prompts

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()

KINDS = ("answer", "not_recorded", "refuse")


_LOCAL_REPLIES = {"refuse": "The lab declined this question.", "not_recorded": "Not recorded in the notebook."}


def gatekeeper_style():
    """'strict' (the default) or 'relaxed', from BLB_GATEKEEPER. Experimental."""
    style = os.environ.get("BLB_GATEKEEPER") or "strict"
    if style not in prompts.GATEKEEPERS:
        raise ValueError(f"BLB_GATEKEEPER must be one of {sorted(prompts.GATEKEEPERS)}")
    return style


def gatekeeper_prompt():
    return prompts.GATEKEEPERS[gatekeeper_style()]


def _render(kind, answer):
    return {"kind": kind, "answer": _LOCAL_REPLIES.get(kind, answer)}


def _lock_for(key):
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


class _EpisodeEnvironment:
    MAX_REFUSALS = 3  # refusals beyond this use up a question, to stop free probing

    def __init__(self, task, protocol, model, facts_dir=None, budget=None, ask_json=chat_json):
        self.ask_json = ask_json
        self.task, self.protocol, self.model = task, protocol, model
        self.facts_path = Path(facts_dir) / f"{task['task_id']}.json" if facts_dir else None
        self.remaining = task["budget"] if budget is None else budget
        self.refusals = 0

    def opening(self):
        return self.task["opening"]

    def _ask(self, question, facts):
        established = "\n".join(f"- Question: {f['question']}\n  Answer: {_render(f['kind'], f['answer'])['answer']}"
                                for f in facts.values() if f["kind"] != "refuse") or "(none yet)"
        system = gatekeeper_prompt().format(opening=self.task["opening"], protocol=self.protocol, established=established)

        def check(r):
            out = []
            if r.get("kind") not in KINDS:
                out.append(f"kind must be one of {list(KINDS)}")
            if not (isinstance(r.get("answer"), str) and r["answer"].strip()):
                out.append("answer is required")
            return out

        r = self.ask_json(self.model, f"QUESTION FROM THE SCIENTIST:\n{question}", system=system,
                      tag=f"entry_gatekeeper:{self.task['task_id']}", validate=check, max_tokens=4000)
        return _render(r["kind"], r["answer"].strip())

    def step(self, question, record=True):
        """Answer one question. Returns kind, answer, consumed (whether a
        question was used up) and remaining_budget."""
        if self.remaining <= 0:
            return {"kind": "refuse", "answer": "No questions remain.", "consumed": False, "remaining_budget": 0}
        key = normalise(question)
        with _lock_for(self.task["task_id"]):
            facts = read_json(self.facts_path, {}) if self.facts_path else {}
            if key in facts:
                ans = _render(facts[key]["kind"], facts[key]["answer"])
            else:
                ans = self._ask(question, facts)
                if record and self.facts_path:
                    facts[key] = {"question": question, **ans}
                    write_json(self.facts_path, facts)
        consumed = ans["kind"] != "refuse"
        if not consumed:
            self.refusals += 1
            consumed = self.refusals > self.MAX_REFUSALS
        if consumed:
            self.remaining -= 1
        return {**ans, "consumed": consumed, "remaining_budget": self.remaining}


class AskEnvironment(_EpisodeEnvironment):
    """Public, scripted-fixture interface. Managed execution constructs its own environment."""
    def step(self, question, record=True):
        if not self.model.startswith("mock:"):
            raise ValueError("Provider-backed gatekeeper turns require managed execution")
        return super().step(question, record)


def public_view(task):
    """The only fields of a task an evaluated agent may be given."""
    return {"task_id": task["task_id"], "split": task["split"], "opening": task["opening"], "budget": task["budget"]}
