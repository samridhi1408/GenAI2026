"""Offline, failure-aware reporting for managed entry-task results."""
import re


# Keep literal numeric components (including leading zeros) and substep letters.
_STEP = re.compile(r"(?:step[ \t]+)?([0-9]+(?:\.[0-9]+)*)(?:([a-z])|\(([a-z])\))?\.?",
                   re.IGNORECASE | re.ASCII)


def step_key(value):
    if type(value) is int and value >= 0:
        value = str(value)
    if not isinstance(value, str):
        return None
    match = _STEP.fullmatch(value.strip())
    if match is None:
        return None
    number, letter, parenthesized = match.groups()
    return number + (letter or parenthesized or "").lower()


def step_assessment(refs, final):
    if not isinstance(refs, list) or any(not isinstance(r, str) or not r.strip() for r in refs):
        raise ValueError("Expected a list of nonempty reference step strings")
    raw = final.get("step") if final else None
    key = step_key(raw)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        prediction = "missing"
    else:
        prediction = "valid" if key is not None else "invalid"
    keys = [step_key(r) for r in refs]
    correct = None
    if refs and key is not None:
        if key in keys:
            correct = True
        elif None not in keys:
            correct = False
    return {"reference_labels": refs, "reference_keys": keys, "prediction_status": prediction,
            "prediction_key": key, "correct": correct}


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator and numerator is not None else None}


def failure_aware_summary(rows):
    judged = [row for row in rows if row["score_status"] == "judged"]
    # Model failures of the gatekeeper or judge are supporting-system failures.
    # Only a solver model failure is an attributable failure to provide an answer.
    failures = {stage: {"model_failure": 0, "infrastructure_failure": 0}
                for stage in ("agent", "gatekeeper", "judge")}
    for row in rows:
        if row["failure_stage"] is not None:
            failures[row["failure_stage"]][row["outcome"]] += 1
    attributable = len(judged) + failures["agent"]["model_failure"]
    unresolved = failures["judge"]["model_failure"] + failures["gatekeeper"]["model_failure"]
    non_infrastructure = attributable + unresolved
    metrics = {"failures_by_stage": failures,
               "unresolved_non_infrastructure_outcomes": unresolved,
               "valid_final_answer_coverage": rate(sum(r["episode"]["final"] is not None for r in rows), len(rows)),
               "successful_scoring_coverage": rate(len(judged), len(rows))}
    for metric in ("top1", "top3"):
        hits = sum(r["score"][metric] for r in judged)
        metrics[metric + "_excluding_infrastructure_failures"] = rate(None if unresolved else hits, non_infrastructure)
        metrics[metric + "_excluding_infrastructure_and_support_failures"] = rate(hits, attributable)
        metrics[metric + "_among_judged"] = rate(hits, len(judged))
    return metrics


def step_summary(rows):
    eligible = [r["step_evaluation"] for r in rows if r["step_evaluation"]["reference_labels"]]
    predicted = [s for s in eligible if s["prediction_status"] == "valid"]
    correct = sum(s["correct"] is True for s in predicted)
    unresolved = sum(s["correct"] is None for s in predicted)
    # An unsupported reference could change the exact numerator. Preserve the
    # counts for review without asserting a comparison that we cannot make.
    numerator = None if unresolved else correct
    return {"eligible_tasks": len(eligible), "valid_predictions": len(predicted), "confirmed_correct": correct,
            "unresolved_comparisons": unresolved, "accuracy_all_eligible": rate(numerator, len(eligible)),
            "accuracy_valid_predictions": rate(numerator, len(predicted)),
            "prediction_coverage": rate(len(predicted), len(eligible))}
