"""Validate and snapshot entry-task inputs before evaluation starts."""

from dataclasses import dataclass, field
from hashlib import sha256
from datetime import date
import json
from pathlib import Path
import re

from ..validate import parse_json
from .env import public_view
from .protocol_view import dataset_path, derive


@dataclass
class Cohort:
    ids: list[str]
    split: str
    selection: dict
    fingerprints: dict
    warnings: list[str]
    inputs: dict = field(default_factory=dict)
    views: dict = field(default_factory=dict)
    protocol_texts: dict = field(default_factory=dict)
    scoring_evidence: dict = field(default_factory=dict)


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value)


def read_record(path, fingerprints, dataset):
    raw = path.read_bytes()
    fingerprints[path.relative_to(dataset).as_posix()] = sha256(raw).hexdigest()
    try:
        obj = parse_json(raw)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected JSON object")
    return obj


def records(dataset, folder, fingerprints):
    directory = dataset_path(dataset, folder)
    if not directory.is_dir():
        raise ValueError(f"Missing {folder}/ directory")
    index = {}
    for path in sorted(directory.glob("*.json")):
        obj = read_record(dataset_path(dataset, folder, path.name), fingerprints, dataset)
        tid = obj.get("task_id")
        if not identifier(tid) or tid != path.stem or tid in index:
            raise ValueError(f"{path}: duplicate, invalid or mismatched task_id")
        index[tid] = obj
    return index


def validate_task(tid, public, private):
    if (set(public) != {"task_id", "split", "opening", "budget"}
            or public != public_view(private)
            or type(private["budget"]) is not int or type(public["budget"]) is not int):
        raise ValueError(f"{tid}: inconsistent public/private fields")
    if public["split"] not in ("development", "test") or public["budget"] < 0:
        raise ValueError(f"{tid}: invalid split or question budget")
    if not isinstance(public["opening"], str) or not public["opening"].strip():
        raise ValueError(f"{tid}: missing opening")
    if not identifier(private.get("pmcid")):
        raise ValueError(f"{tid}: invalid pmcid")
    fixes = private.get("fixes")
    if not isinstance(fixes, list) or not fixes:
        raise ValueError(f"{tid}: missing reference fixes")
    seen = set()
    for fix in fixes:
        if (not isinstance(fix, dict) or not identifier(fix.get("id"))
                or fix["id"] in seen or fix["id"] == "none"
                or not isinstance(fix.get("fix"), str) or not fix["fix"].strip()):
            raise ValueError(f"{tid}: invalid reference fix or duplicate fix ID")
        seen.add(fix["id"])
    refs = private.get("step_refs")
    if ((refs is not None and (not isinstance(refs, list) or any(not isinstance(s, str) or not s.strip() for s in refs)))
            or (private.get("symptom_solved") is not None and type(private["symptom_solved"]) is not bool)):
        raise ValueError(f"{tid}: invalid scoring fields")


def prepare(dataset, split=None, limit=None, task_ids=None, *, snapshot=False):
    dataset = Path(dataset)
    if split not in (None, "development", "test", "all"):
        raise ValueError("Invalid split")
    if limit is not None and (type(limit) is not int or limit < 1 or task_ids is not None):
        raise ValueError("limit must be positive and cannot accompany a manifest")
    fingerprints = {}
    public = records(dataset, "public", fingerprints)
    private = records(dataset, "private", fingerprints)
    accepted = {tid for tid, task in private.items() if task.get("status") == "accepted"}
    if accepted != public.keys():
        raise ValueError(f"Unpaired accepted/public IDs: {sorted(accepted ^ public.keys())}")
    config = parse_json(dataset_path(dataset, "config.json").read_bytes())
    cutoff = config.get("test_cutoff_date")
    if cutoff is not None:
        cutoff = date.fromisoformat(cutoff)
    articles = {}
    for tid, record in public.items():
        try:
            task = private[tid]
            validate_task(tid, record, task)
            if articles.setdefault(task["pmcid"], record["split"]) != record["split"]:
                raise ValueError("Article appears in multiple splits")
            if "test_cutoff_date" in task and (cutoff is None or task["test_cutoff_date"] != cutoff.isoformat()):
                raise ValueError("Conflicting declared publication cutoff")
            if cutoff is not None:
                published = date.fromisoformat(task.get("date") or "")
                if ("test" if published >= cutoff else "development") != record["split"]:
                    raise ValueError("Task split disagrees with publication cutoff")
            if "question_budget" in config and record["budget"] != config["question_budget"]:
                raise ValueError("Question budget disagrees with configuration")
        except KeyError as exc:
            raise ValueError(f"{tid}: missing private field {exc}") from exc

    manifest_hash = None
    if task_ids is None:
        effective_split = split or "test"
        ids = [tid for tid in public if effective_split in ("all", public[tid]["split"])][:limit]
    else:
        raw = Path(task_ids).read_bytes()
        manifest_hash = sha256(raw).hexdigest()
        ids = parse_json(raw)
        if not isinstance(ids, list) or not all(identifier(tid) for tid in ids):
            raise ValueError("Manifest must be an ordered JSON array of task IDs")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate task IDs in manifest")
        unknown = set(ids) - public.keys()
        if unknown:
            raise ValueError(f"Unknown or unaccepted task IDs: {sorted(unknown)}")
        splits = {public[tid]["split"] for tid in ids}
        if len(splits) > 1 and split != "all":
            raise ValueError("Mixed-split manifests require explicit --split all")
        effective_split = split or next(iter(splits), "test")
        if effective_split != "all" and splits - {effective_split}:
            raise ValueError("Manifest conflicts with requested split")
    if not ids:
        raise ValueError("Empty evaluation cohort")

    warnings = []
    protocols = {}
    inputs = {}
    details, views, derived, evidence = {}, {}, {}, {}
    for tid in ids:
        task = private[tid]
        evidence[tid] = {"fix_ids": [f["id"] for f in task["fixes"]], "budget": public[tid]["budget"],
                         "split": public[tid]["split"],
                         **{k: task[k] for k in ("symptom_solved", "step_refs") if k in task}}
        for field in ("date", "pipeline_commit", "symptom_solved", "step_refs"):
            if field not in task or task[field] in (None, ""):
                warnings.append(f"{tid}: missing {field}")
        pmcid = task["pmcid"]
        if pmcid not in protocols:
            path = dataset_path(dataset, "protocols", f"{pmcid}.txt")
            raw = path.read_bytes()
            protocol = raw.decode("utf-8")
            if not protocol.strip():
                raise ValueError(f"{path}: empty protocol")
            protocols[pmcid] = protocol.replace("\r\n", "\n").replace("\r", "\n")
            fingerprints[path.relative_to(dataset).as_posix()] = sha256(raw).hexdigest()
            details[pmcid] = {"source": "fixture_export", "view_sha256": sha256(raw).hexdigest()}
            xml = dataset_path(dataset, "corpus", "xml", f"{pmcid}.xml")
            if (dataset / "corpus/xml").exists() and not xml.is_file():
                raise ValueError("Missing archived XML for selected article")
            if xml.exists():
                xml_raw = xml.read_bytes()
                protocol, details[pmcid] = derive(xml, xml_raw, task, config.get("max_protocol_chars", 60000))
                fingerprints[xml.relative_to(dataset).as_posix()] = details[pmcid]["xml_sha256"]
                derived[pmcid] = protocols[pmcid] = protocol
        view = details[pmcid]
        views[tid] = {**view, "review_digest": digest_json([tid, public[tid], fingerprints[f"private/{tid}.json"], view])}
        if snapshot:
            inputs[tid] = (public[tid], task, protocols[pmcid])
    selection = {"split_argument": split, "effective_split": effective_split, "limit": limit,
                 "manifest_sha256": manifest_hash}
    return Cohort(ids, effective_split, selection, fingerprints, warnings, inputs, views, derived, evidence)


def digest_json(value):
    raw = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()
