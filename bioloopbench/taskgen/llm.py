"""Provider-neutral chat client with an on-disk cache.

A model is named ``provider:model_id``:

  gemini:<id>      Google Generative Language REST API (GEMINI_API_KEY; refused
                   after GEMINI_KEY_STOP_AFTER, see docs/api-keys.md)
  anthropic:<id>   Anthropic SDK (credentials resolved by the SDK)
  openai:<id>      Any OpenAI-compatible chat-completions endpoint
                   (OPENAI_API_KEY, OPENAI_BASE_URL; e.g. a local vLLM server)
  openrouter:<id>  OpenRouter (OPENROUTER_API_KEY); reports the cost of each call
  mock:<name>      Scripted responses for tests (see ``MockBackend``)

Every call is cached on (model, system, messages, tag). ``tag`` lets a caller
ask for independent samples of the same prompt. Set ``MAX_COST_USD`` to stop a
run once the providers' reported spend passes a limit. Evaluated models are never
given a fallback model: a refusal is returned as a failed call so that results
always describe the model that was named.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


class LLMError(RuntimeError):
    pass


class Refusal(LLMError):
    pass


class InvalidProviderResponse(RuntimeError):
    """A transport receipt without a usable scientific response."""


def _observation(data, *, gemini=False):
    def safe(value):
        return value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_./:@ -]{1,160}", value) else None
    return {k: safe(data.get(a)) for k, a in (
        ("served_model", "modelVersion" if gemini else "model"),
        ("route", "provider"), ("receipt_id", "responseId" if gemini else "id"))}


def _reject_receipt(usage, observation, *, refusal=False):
    exc = Refusal("Explicit provider refusal") if refusal else InvalidProviderResponse("Invalid provider response")
    exc.usage, exc.observation = usage, observation
    raise exc


def _capability_evidence(obj):
    """Provider metadata only. Ordinary answer text is never scanned for keywords."""
    if isinstance(obj, list):
        return any(_capability_evidence(item) for item in obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            name = re.sub("[^a-z]", "", key.casefold())
            if any(term in name for term in ("grounding", "citation", "tool", "plugin", "search",
                                              "retrieval", "functioncall", "codeexecution", "annotation")) and value:
                return True
            if name in ("finishreason", "nativefinishreason") and isinstance(value, str) and value.lower() in (
                    "tool_calls", "function_call", "unexpected_tool_call", "malformed_function_call"):
                return True
            if _capability_evidence(value):
                return True
    return False


def _chat_tokens_valid(usage):
    def count(n):
        return type(n) is int and n >= 0

    known = {"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details", "completion_tokens_details"}
    if any("token" in key.lower() and key not in known for key in usage):
        return False
    incoming, outgoing = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not count(incoming) or not count(outgoing):
        return False
    total = usage.get("total_tokens", incoming + outgoing)
    if not count(total) or total != incoming + outgoing:
        return False
    for field, parent, supported in (
            ("prompt_tokens_details", incoming, {"cached_tokens", "audio_tokens"}),
            ("completion_tokens_details", outgoing, {"reasoning_tokens", "audio_tokens",
                                                     "accepted_prediction_tokens", "rejected_prediction_tokens"})):
        if field in usage:
            details = usage[field]
            if (not isinstance(details, dict) or details.keys() - supported
                    or any(not count(v) or v > parent for v in details.values())):
                return False
            if (field == "completion_tokens_details" and
                    details.get("accepted_prediction_tokens", 0) + details.get("rejected_prediction_tokens", 0) > parent):
                return False
    return True


def _managed_chat(d):
    u = d.get("usage")
    u = u if isinstance(u, dict) else {}
    usage = u.get("prompt_tokens"), u.get("completion_tokens"), u.get("cost")
    observation = _observation(d)
    if not _chat_tokens_valid(u):
        observation["invalid_token_usage"] = True
        usage = None, None, u.get("cost")
    if _capability_evidence(d):
        observation["capability_violation"] = True
        _reject_receipt(usage, observation)
    if d.get("provider") is not None and observation["route"] is None:
        observation["identity_violation"] = True
        _reject_receipt(usage, observation)
    choices = d.get("choices")
    if (set(d) - {"id", "object", "created", "model", "provider", "choices", "usage",
                  "system_fingerprint", "service_tier"} or not isinstance(choices, list) or len(choices) != 1):
        _reject_receipt(usage, observation)
    c = choices[0]
    if not isinstance(c, dict) or set(c) - {"index", "message", "finish_reason", "native_finish_reason", "logprobs"}:
        _reject_receipt(usage, observation)
    msg = c.get("message")
    if not isinstance(msg, dict) or set(msg) - {"role", "content", "refusal"} or msg.get("role", "assistant") != "assistant":
        _reject_receipt(usage, observation)
    if c.get("native_finish_reason") not in (None, "stop", "STOP", "content_filter"):
        _reject_receipt(usage, observation)
    if msg.get("refusal") is not None and not isinstance(msg["refusal"], str):
        _reject_receipt(usage, observation)
    if c.get("finish_reason") == "content_filter" or (c.get("finish_reason") == "stop"
            and isinstance(msg.get("refusal"), str) and msg["refusal"].strip()):
        _reject_receipt(usage, observation, refusal=True)
    text = msg.get("content")
    if (c.get("finish_reason") != "stop" or c.get("native_finish_reason") not in (None, "stop", "STOP")
            or not isinstance(text, str) or not text.strip()):
        _reject_receipt(usage, observation)
    return text, *usage, observation


def _managed_gemini(d):
    u = d.get("usageMetadata")
    u = u if isinstance(u, dict) else {}
    tin, candidates = u.get("promptTokenCount"), u.get("candidatesTokenCount")
    thoughts = u.get("thoughtsTokenCount", 0)
    def count(n):
        return type(n) is int and n >= 0
    # Cached input is a subset of prompt tokens. Tool billing is unsupported.
    components_ok = all(count(n) for k, n in u.items() if k.endswith("TokenCount"))
    totals = {"promptTokensDetails": tin, "candidatesTokensDetails": candidates,
              "cacheTokensDetails": u.get("cachedContentTokenCount"),
              "toolUsePromptTokensDetails": u.get("toolUsePromptTokenCount")}
    for field, details in u.items():
        if field.endswith("TokensDetails"):
            if not isinstance(details, list) or any(not isinstance(item, dict) or not count(item.get("tokenCount"))
                                                    for item in details):
                components_ok = False
            elif details and sum(item["tokenCount"] for item in details) != totals.get(field):
                components_ok = False
    valid = (components_ok and count(tin) and count(candidates) and count(thoughts)
             and u.get("cachedContentTokenCount", 0) <= tin and not u.get("toolUsePromptTokenCount")
             and u.get("totalTokenCount", tin + candidates + thoughts) == tin + candidates + thoughts)
    usage = (tin if count(tin) else None, candidates + thoughts if valid else None, None)
    observation = _observation(d, gemini=True)
    if _capability_evidence(d):
        observation["capability_violation"] = True
        _reject_receipt(usage, observation)
    if set(d) - {"modelVersion", "responseId", "candidates", "usageMetadata", "promptFeedback", "createTime"}:
        _reject_receipt(usage, observation)
    feedback = d.get("promptFeedback") or {}
    if isinstance(feedback, dict) and feedback.get("blockReason") in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT"):
        _reject_receipt(usage, observation, refusal=True)
    choices = d.get("candidates")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        _reject_receipt(usage, observation)
    c = choices[0]
    if set(c) - {"index", "content", "finishReason", "safetyRatings", "avgLogprobs", "tokenCount"}:
        _reject_receipt(usage, observation)
    if c.get("finishReason") in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT"):
        _reject_receipt(usage, observation, refusal=True)
    content = c.get("content")
    parts = content.get("parts") if isinstance(content, dict) and not (content.keys() - {"role","parts"}) else None
    if (c.get("finishReason") != "STOP" or not isinstance(parts, list) or not parts
            or any(not isinstance(p, dict) or set(p) - {"text", "thought"} or not isinstance(p.get("text"), str)
                   for p in parts)):
        _reject_receipt(usage, observation)
    text = "".join(p["text"] for p in parts if not p.get("thought"))
    if not text.strip():
        _reject_receipt(usage, observation)
    return text, *usage, observation


class BudgetExceeded(RuntimeError):
    """Deliberately not an LLMError, so nothing downstream swallows it."""


_lock = threading.Lock()
USAGE: dict[str, dict[str, int]] = {}


MAX_COST_USD: float | None = None


def total_cost():
    with _lock:
        return sum(u["cost_usd"] for u in USAGE.values())


def _count(model, calls=0, cached=0, input_tokens=0, output_tokens=0, cost=0.0):
    with _lock:
        u = USAGE.setdefault(model, {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        u["calls"] += calls
        u["cached"] += cached
        u["input_tokens"] += input_tokens or 0
        u["output_tokens"] += output_tokens or 0
        u["cost_usd"] += cost or 0.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _post(url, body, headers, timeout=300, retries=8, *, single_attempt=False):
    data = json.dumps(body).encode()
    if single_attempt:
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        opener = urllib.request.build_opener(_NoRedirect())
        single_attempt()  # Durably mark the one authorized transport attempt.
        try:
            with opener.open(req, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                data = json.load(exc)
            except (ValueError, TypeError, AttributeError):
                raise exc from None
            finally:
                exc.close()
            if isinstance(data, dict):
                return {**data, "error": data.get("error") or True}
            raise
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code in (408, 429) or e.code >= 500:
                time.sleep(min(60, 4 * 2**attempt))
                continue
            raise LLMError(f"HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries - 1:
                raise LLMError(f"network error: {e}") from None
            time.sleep(min(60, 4 * 2**attempt))
    raise LLMError("request failed after retries")


# STOP using the current GEMINI_API_KEY after this date: its credits expire.
# See docs/api-keys.md. Change this (or set the environment variable of the same
# name) only when the key has been replaced.
GEMINI_KEY_STOP_AFTER = "2026-11-19"


def _gemini(model, system, messages, max_tokens, *, managed=False):
    stop = os.environ.get("GEMINI_KEY_STOP_AFTER", GEMINI_KEY_STOP_AFTER)
    # Compared in UTC, which is ahead of US time zones, so the key is dropped
    # early rather than late whichever zone the credit expiry is counted in.
    if stop and time.strftime("%Y-%m-%d", time.gmtime()) > stop:
        raise LLMError(f"the Gemini key must not be used after {stop} (docs/api-keys.md); "
                       "switch this role to openrouter:google/<model>")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    body = {
        "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                      "parts": [{"text": m["content"]}]} for m in messages],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    d = _post(url, body, {"x-goog-api-key": key}, single_attempt=managed)
    if managed:
        return _managed_gemini(d)
    u = d.get("usageMetadata") or {}
    tin, candidates = u.get("promptTokenCount"), u.get("candidatesTokenCount")
    tout = candidates + (u.get("thoughtsTokenCount") or 0) if candidates is not None else None
    cands = d.get("candidates") or []
    if not cands:
        exc = Refusal(f"no candidates: {json.dumps(d.get('promptFeedback'))}")
        exc.usage = (tin, tout, None)
        raise exc
    parts = cands[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        exc = Refusal(f"empty response, finishReason={cands[0].get('finishReason')}")
        exc.usage = (tin, tout, None)
        raise exc
    out = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
    return text, u.get("promptTokenCount", 0), out


def _chat_completions(base, key, body, *, managed=False):
    d = _post(f"{base}/chat/completions", body, {"Authorization": f"Bearer {key}"} if key else {}, single_attempt=managed)
    if managed:
        return _managed_chat(d)
    if "choices" not in d:
        raise LLMError(f"unexpected response: {json.dumps(d)[:300]}")
    text = d["choices"][0]["message"].get("content") or ""
    u = d.get("usage") or {}
    usage = u.get("prompt_tokens"), u.get("completion_tokens"), u.get("cost")
    if not text:
        exc = Refusal(f"empty response, finish_reason={d['choices'][0].get('finish_reason')}")
        exc.usage = usage
        raise exc
    return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), u.get("cost") or 0.0


def _openai(model, system, messages, max_tokens, *, managed=False):
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return _chat_completions(base, os.environ.get("OPENAI_API_KEY", ""),
                             {"model": model, "messages": msgs, "max_completion_tokens": max_tokens}, managed=managed)


def _openrouter(model, system, messages, max_tokens, *, managed=False):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise LLMError("OPENROUTER_API_KEY is not set")
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return _chat_completions("https://openrouter.ai/api/v1", key,
                             {"model": model, "messages": msgs, "max_tokens": max_tokens, "usage": {"include": True}}, managed=managed)


_anthropic_client = None


def _anthropic(model, system, messages, max_tokens, *, get_client=None):
    global _anthropic_client
    try:
        import anthropic
    except ImportError:
        raise LLMError("pip install anthropic to use anthropic: models") from None
    if get_client is None:
        if _anthropic_client is None:
            _anthropic_client = anthropic.Anthropic(max_retries=5)
        client = _anthropic_client
    else:
        client = get_client(anthropic)
    kwargs = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system:
        kwargs["system"] = system
    try:
        # Streaming keeps long generations under the HTTP timeout.
        with client.messages.stream(**kwargs) as stream:
            r = stream.get_final_message()
    except anthropic.APIStatusError as e:
        raise LLMError(f"anthropic {e.status_code}: {e.message}") from None
    except anthropic.APIConnectionError as e:
        raise LLMError(f"anthropic connection error: {e}") from None
    if r.stop_reason == "refusal":
        category = getattr(r.stop_details, "category", None) if r.stop_details else None
        raise Refusal(f"refusal (category={category})")
    text = "".join(b.text for b in r.content if b.type == "text")
    if not text:
        raise Refusal(f"empty response, stop_reason={r.stop_reason}")
    return text, r.usage.input_tokens, r.usage.output_tokens


class MockBackend:
    """Route prompts to scripted handlers: ``handler(system, messages) -> str``."""

    handlers: dict[str, object] = {}

    @classmethod
    def call(cls, model, system, messages, max_tokens):
        if model not in cls.handlers:
            raise LLMError(f"no mock handler registered for {model!r}")
        return cls.handlers[model](system, messages), 0, 0


_BACKENDS = {"gemini": _gemini, "openai": _openai, "openrouter": _openrouter, "anthropic": _anthropic, "mock": MockBackend.call}

CACHE_DIR: Path | None = None  # set by the pipeline; None disables caching


def default_max_tokens():
    """Output limit for calls that do not set one. BLB_MAX_OUTPUT_TOKENS overrides
    the default of 16000: raise it for models that reason at length, lower it for
    local models with a small context window."""
    return int(os.environ.get("BLB_MAX_OUTPUT_TOKENS") or 16000)


def chat(model, messages, *, system="", max_tokens=None, tag="", cache=True):
    """Return the model's text reply. ``messages`` is a list of role/content dicts
    or a single user string."""
    if max_tokens is None:
        max_tokens = default_max_tokens()
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    provider, _, model_id = model.partition(":")
    if provider not in _BACKENDS or not model_id:
        raise LLMError(f"model must be 'provider:model_id', got {model!r}")
    path = None
    if cache and CACHE_DIR is not None and provider != "mock":
        key = hashlib.sha256(json.dumps([model, system, messages, tag], sort_keys=True).encode()).hexdigest()
        path = CACHE_DIR / key[:2] / f"{key}.json"
        if path.exists():
            _count(model, cached=1)
            return json.loads(path.read_text())["text"]
    if MAX_COST_USD is not None and total_cost() >= MAX_COST_USD:
        raise BudgetExceeded(f"spend of ${total_cost():.2f} has reached the limit of ${MAX_COST_USD:.2f}")
    text, tin, tout, *cost = _BACKENDS[provider](model_id, system, messages, max_tokens)
    _count(model, calls=1, input_tokens=tin, output_tokens=tout, cost=cost[0] if cost else 0.0)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"model": model, "tag": tag, "text": text}))
        tmp.replace(path)
    return text


def parse_json(text):
    """Extract the first JSON object or array from a model reply."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return obj


def chat_json(model, messages, *, system="", max_tokens=None, tag="", validate=None, attempts=3, request=None):
    """Call ``chat`` and parse JSON. ``validate(obj)`` returns a list of problems;
    on a parse failure or any problem the model is shown the error and asked to
    correct its reply."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    messages = list(messages)
    if max_tokens is None:
        max_tokens = default_max_tokens()
    last = "no attempt made"
    for i in range(attempts):
        reply = (request or chat)(model, messages, system=system, max_tokens=max_tokens, tag=f"{tag}#{i}" if i else tag)
        try:
            obj = parse_json(reply)
            # The checkpoint writer requires finite JSON and valid UTF-8.
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            problems = validate(obj) if validate else []
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
            problems = [f"reply could not be read as the requested JSON: {e}"]
            obj = None
        if not problems:
            return obj
        last = "; ".join(problems[:8])
        messages += [{"role": "assistant", "content": reply.encode("utf-8", "backslashreplace").decode()},
                     {"role": "user", "content": "Your reply had these problems:\n- " + "\n- ".join(problems[:12])
                      + "\nReturn the complete corrected JSON only."}]
    raise LLMError(f"no valid JSON after {attempts} attempts: {last}")
