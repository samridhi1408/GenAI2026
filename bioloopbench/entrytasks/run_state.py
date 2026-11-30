"""Evaluation configuration and write-once preparation metadata."""

from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path
import re
import subprocess
from uuid import uuid4

from ..taskgen import llm
from ..taskgen.store import write_json
from ..validate import parse_json
from .agent import MODES
from .isolation import deployment
from .spending import CACHE_VERSION, endpoint_identity, validate_policy
from .preflight import digest_json, prepare
from .protocol_view import RULES, dataset_path


MODEL_ID = re.compile(r"[a-z]+:[A-Za-z0-9][A-Za-z0-9._-]*(?:[/:@][A-Za-z0-9][A-Za-z0-9._-]*)*")


LEGACY_EXECUTION_POLICY = {"reply_cache_version": 1, "scope": "single_run",
                    "gatekeeper_facts": "fresh_per_episode_rebuild_on_restart"}


EXECUTION_POLICY = {**LEGACY_EXECUTION_POLICY, "reply_cache_version": CACHE_VERSION, "accounting_version": 2}


def configuration(model, modes, cfg, overrides):
    if not isinstance(cfg, dict) or not isinstance(cfg.get("models"), dict):
        raise ValueError("Dataset config requires a models object")
    if not isinstance(overrides, dict) or overrides.keys() - {"models", "workers", "max_cost_usd", "model_revisions", "spending"}:
        raise ValueError("Unknown evaluation configuration option")
    roles = overrides.get("models", {})
    revisions = overrides.get("model_revisions", {})
    if not isinstance(roles, dict) or roles.keys() - {"gatekeeper", "judge"}:
        raise ValueError("Model overrides support judge and gatekeeper")
    if not isinstance(revisions, dict) or revisions.keys() - {"agent", "judge", "gatekeeper"}:
        raise ValueError("Unknown model revision role")
    if not modes or len(modes) != len(set(modes)) or set(modes) - set(MODES):
        raise ValueError("Expected distinct supported evaluation modes")
    workers = overrides.get("workers", cfg.get("workers"))
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if "max_cost_usd" not in cfg and "max_cost_usd" not in overrides:
        raise ValueError("Missing max_cost_usd")
    cost = overrides.get("max_cost_usd", cfg.get("max_cost_usd"))
    if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
        raise ValueError("Invalid max_cost_usd")
    models = {}
    for role in ("agent", "gatekeeper", "judge"):
        requested = model if role == "agent" else roles.get(role, cfg["models"].get(role))
        effective = revisions.get(role, requested)
        for value in (requested, effective):
            if not isinstance(value, str) or not MODEL_ID.fullmatch(value):
                raise ValueError(f"Invalid model identifier for {role}")
        provider = requested.split(":", 1)[0]
        if provider not in llm._BACKENDS or effective.split(":", 1)[0] != provider:
            raise ValueError(f"Invalid provider or revision provider for {role}")
        endpoint = endpoint_identity(provider)
        transport = {"http_attempts": 8, "timeout_seconds": 300}
        if provider == "anthropic":
            transport = {"sdk_max_retries": 5, "timeout_seconds": None}
        elif provider == "mock":
            transport = {}
        models[role] = {"isolation": deployment(role, requested, effective, endpoint), "requested": requested, "effective": effective,
                        "requested_revision": revisions.get(role), "resolved_revision": None,
                        "endpoint": "provider default" if endpoint == provider else "custom (redacted)",
                        "endpoint_identity": endpoint,
                        "provider": provider, "transport": transport, "max_output_tokens": 16000 if role == "agent" else 4000}
    spending = validate_policy(overrides.get("spending"), models, modes, workers)
    if spending is not None:
        for role in spending["roles"]:
            if models[role]["provider"] != "mock":
                models[role]["transport"] = {"http_attempts": 1, "redirects": False, "timeout_seconds": 300}
    return {"spending": spending, "models": models, "modes": list(modes), "workers": workers, "max_cost_usd": cost,
            "temperature": None, "seed": None, "json_attempts": 3}


def code_state():
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=root,
                                       stderr=subprocess.DEVNULL, text=True).strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=all"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    sources = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in sorted((root / "bioloopbench").rglob("*.py"))}
    return {"commit": commit, "dirty": dirty, "source_sha256": sources,
            "prompt_sha256": sources["bioloopbench/entrytasks/prompts.py"]}


def prepare_run(run, model, modes, split=None, limit=None, *, task_ids=None, output_root=None,
                eval_config=None, require_clean=False):
    """Validate inputs and publish a preparation record. No executor or runtime state is needed."""
    dataset = Path(run).absolute()
    if dataset.resolve() != dataset:
        raise ValueError("Linked dataset path")
    raw = dataset_path(dataset, "config.json").read_bytes()
    overrides = parse_json(Path(eval_config).read_bytes()) if eval_config is not None else {}
    config = configuration(model, modes, parse_json(raw), overrides)
    cohort = prepare(dataset, split, limit, task_ids)
    root = (Path(output_root) if output_root else dataset.with_name(dataset.name + "-evaluations")).resolve()
    if root.is_relative_to(dataset):
        raise ValueError("Output directory must be outside the dataset")
    code = code_state()
    if require_clean and code["dirty"] is not False:
        raise ValueError("This run requires a verified clean checkout")
    now = datetime.now(timezone.utc)
    run_id = "evaluation-run-" + now.strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex
    out = root / run_id
    files = dict(cohort.fingerprints)
    files["config.json"] = sha256(raw).hexdigest()
    metadata = {"format_version": 3, "scoring_evidence": cohort.scoring_evidence, "status": "prepared", "run_id": run_id, "created_utc": now.isoformat(),
                "require_clean": require_clean, "code": code, "evaluation": config,
                "selection": cohort.selection, "cohort_sha256": digest_json(cohort.ids),
                "dataset_inputs_sha256": digest_json(files), "input_file_sha256": files,
                "fingerprint_scope": "all public/private JSON, selected protocol exports, available source XML and dataset config",
                "protocol_rules": RULES, "protocol_views": cohort.views, "cache_policy": EXECUTION_POLICY, "warnings": cohort.warnings}
    if code["commit"] is None:
        metadata["warnings"] = [*cohort.warnings, "Git provenance unavailable"]
    metadata["run_fingerprint"] = digest_json(metadata)
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(mode=0o700)
    if cohort.protocol_texts:
        views = out / "protocol-views"
        views.mkdir(mode=0o700)
        for article, text in cohort.protocol_texts.items():
            (views / (article + ".txt")).write_bytes(text.encode())
    write_json(out / "cohort.json", cohort.ids)
    # Publish the prepared status only after its cohort exists.
    write_json(out / "run.json", metadata)
    return out
