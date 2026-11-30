"""Trusted release approvals. No external deployment or scientific view has been approved."""
from hashlib import sha256
import hmac
import os
import re


# Keyed by (role, requested model, effective model, endpoint identity). Entries
# require independent deployment/account review, outside user-supplied run config.
TEXT_ONLY_DEPLOYMENTS = {}
REVIEWED_INPUTS = frozenset()


def deployment(role, requested, effective, endpoint):
    provider = effective.split(":", 1)[0]
    for model in (requested, effective):
        selector = model.split(":", 1)[1].lower()
        if (":" in selector or re.search(r"(?:^|[-/_.])(online|search|auto|sonar|deep-research)(?:$|[-/_.])", selector)):
            raise ValueError("Search and automatic routing selectors are prohibited")
    approval = "local-scripted" if provider == "mock" else None
    # Aggregators and SDK deployments need independently verified routing and
    # response contracts before their adapters can be admitted here.
    served_model = route = None
    if provider in ("openai", "gemini"):
        entry = TEXT_ONLY_DEPLOYMENTS.get((role, requested, effective, endpoint))
        if entry is not None:
            approval = entry["deployment_id"]
            served_model, route = entry["served_model"], entry["route"]
            if not served_model or not approval:
                raise ValueError("Reviewed deployment requires an identity and a served-model identifier")
    return {"policy": "reviewed-text-only-v1", "deployment_id": approval,
            "required_served_model": served_model, "required_route": route,
            "retrieval": False, "tools": False, "automatic_routing": False}


def check_account(role, model):
    if model["provider"] == "mock":
        return
    key = (role, model["requested"], model["effective"], model["endpoint_identity"])
    entry = TEXT_ONLY_DEPLOYMENTS.get(key)
    credential = (os.environ.get("OPENAI_API_KEY") if model["provider"] == "openai" else
                  os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if (model["provider"] not in ("openai", "gemini") or not entry or not credential
            or entry["deployment_id"] != model["isolation"]["deployment_id"]
            or not hmac.compare_digest(sha256(credential.encode()).hexdigest(), entry["credential_sha256"])):
        raise ValueError(f"No verified deployment credential for {role}")


def check_live(cfg, cohort):
    active = ["agent", "judge"] + (["gatekeeper"] if "ask" in cfg["modes"] else [])
    if all(cfg["models"][role]["provider"] == "mock" for role in active):
        return
    for role in active:
        model = cfg["models"][role]
        if not model["isolation"]["deployment_id"]:
            raise ValueError(f"No approved text-only deployment for {role}")
        check_account(role, model)
    if "ask" in cfg["modes"]:
        raise ValueError("Live ask requires review of successful gatekeeper answers")
    for tid in cohort.ids:
        view = cohort.views[tid]
        if view["review_digest"] not in REVIEWED_INPUTS or (view["source"] != "archived_xml"
                or view["diagnostics"]["ambiguous_heading"] or view["diagnostics"]["own_title_present"]):
            raise ValueError("Opening and derived protocol require independent review")
