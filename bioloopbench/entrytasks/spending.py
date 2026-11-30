"""Run-local request admission, raw replies and usage receipts. Money is reserved in micro-USD."""
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
import os
import re
import sqlite3
import threading
import time

from ..taskgen import llm
from .isolation import check_account
from .execution_store import checked, ensure_dir, put, seal, sync_dir
from .preflight import digest_json


CACHE_VERSION = 2


def endpoint_identity(provider):
    variable = {"openai": "OPENAI_BASE_URL", "anthropic": "ANTHROPIC_BASE_URL"}.get(provider)
    custom = os.environ.get(variable) if variable else None
    return sha256(custom.encode()).hexdigest() if custom is not None else provider


class SpendingPaused(llm.BudgetExceeded):
    pass


class ProviderFailure(Exception):
    pass


def amount(value):
    if type(value) not in (int, float, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?", str(value)):
        raise ValueError("Expected a nonnegative decimal USD amount")
    number = Decimal(str(value))
    if number > 1000000000 or number.as_tuple().exponent < -12:
        raise ValueError("USD amount outside supported precision or range")
    return number


def micros(usd):
    return int((usd * 1000000).to_integral_value(rounding=ROUND_CEILING))


def validate_policy(policy, models, modes, workers):
    active = {"agent", "judge"} | ({"gatekeeper"} if "ask" in modes else set())
    if policy is None:
        return None  # Preparation is also useful without authorization; dispatch checks this.
    if not isinstance(policy, dict) or set(policy) != {"max_usd", "max_workers", "roles"}:
        raise ValueError("Expected spending max_usd, max_workers and approved roles")
    cap = amount(policy["max_usd"])
    if cap * 1000000 != micros(cap) or type(policy["max_workers"]) is not int or not 1 <= workers <= policy["max_workers"]:
        raise ValueError("Invalid spending precision or authorized concurrency")
    roles = policy["roles"]
    if not isinstance(roles, dict) or set(roles) != active:
        raise ValueError("Authorize exactly the model roles used by these modes")
    for role, item in roles.items():
        model = models[role]
        if not isinstance(item, dict) or item.get("model") != model["effective"]:
            raise ValueError(f"Authorization must name the effective {role} model")
        if model["provider"] == "mock" and item == {"model": model["effective"]}:
            continue
        if (set(item) != {"model", "basis", "input_usd_per_million", "output_usd_per_million", "pricing_source_sha256"}
                or model["provider"] not in ("openai", "openrouter", "gemini")
                or item["basis"] not in ("reported", "token_rates")
                or (item["basis"] == "reported" and model["provider"] != "openrouter")
                or not isinstance(item["pricing_source_sha256"], str)
                or not re.fullmatch("[a-f0-9]{64}", item["pricing_source_sha256"])):
            raise ValueError(f"Unsupported spending policy or pricing provenance for {role}")
        if min(amount(item["input_usd_per_million"]), amount(item["output_usd_per_million"])) <= 0:
            raise ValueError("Supply positive input and output rates")
    return policy


def require_authorization(cfg):
    roles = ["agent", "judge"] + (["gatekeeper"] if "ask" in cfg["modes"] else [])
    if cfg.get("spending") is None and any(cfg["models"][r]["provider"] != "mock" for r in roles):
        raise ValueError("Live execution requires a spending policy frozen by --prepare-only")
    providers = {cfg["models"][r]["provider"] for r in roles}
    if "openrouter" in providers and not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Missing OpenRouter credential")
    if "gemini" in providers:
        stop = os.environ.get("GEMINI_KEY_STOP_AFTER", llm.GEMINI_KEY_STOP_AFTER)
        if stop and time.strftime("%Y-%m-%d", time.gmtime()) > stop:
            raise ValueError("Gemini credential stop date has passed")
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise ValueError("Missing Gemini credential")


def estimate(price, tin, tout):
    # USD per million tokens is numerically micro-USD per token.
    if "basis" not in price:
        return 0
    return int((amount(price["input_usd_per_million"]) * tin + amount(price["output_usd_per_million"]) * tout)
               .to_integral_value(rounding=ROUND_CEILING))


def empty_usage():
    return {"requests": 0, "hits": 0, "input_tokens": 0, "output_tokens": 0, "reported_cost_usd": 0.0,
            "missing_reported_cost": 0, "missing_input_tokens": 0, "missing_output_tokens": 0,
            "estimated_microusd": 0}


def add_usage(usage, event):
    if event["state"] == "hit":
        usage["hits"] += 1
    else:
        usage["requests"] += 1
        usage["input_tokens"] += event["input_tokens"] or 0
        usage["output_tokens"] += event["output_tokens"] or 0
        usage["reported_cost_usd"] += float(event["reported_usd"] or 0)
        usage["missing_reported_cost"] += event["reported_usd"] is None
        usage["missing_input_tokens"] += event["input_tokens"] is None
        usage["missing_output_tokens"] += event["output_tokens"] is None
        usage["estimated_microusd"] += event["estimated_microusd"] or 0


def counters():
    return dict(attempts=0, initial_attempts=0, correction_attempts=0, cache_hits=0,
                logical_invocations=0, correction_lookups=0, transport_attempts=0,
                input_tokens=0, output_tokens=0, missing_input_tokens=0, missing_output_tokens=0,
                reported_usd=Decimal(0), missing_reported_cost=0, token_rate_estimate_microusd=0,
                accounted_microusd=0, pending_attempts=0, uncertain_attempts=0, unresolved_reservations_microusd=0)


def summarize(group, row):
    state = row["state"]
    group["correction_lookups" if row["correction"] else "logical_invocations"] += 1
    if state == "hit":
        group["cache_hits"] += 1
        return
    group["attempts"] += 1
    group["transport_attempts"] += row["transport_started"]
    group["correction_attempts" if row["correction"] else "initial_attempts"] += 1
    for field in ("input_tokens", "output_tokens"):
        if row[field] is None:
            group["missing_" + field] += 1
        else:
            group[field] += row[field]
    if row["reported_usd"] is None:
        group["missing_reported_cost"] += 1
    else:
        group["reported_usd"] += Decimal(row["reported_usd"])
    group["token_rate_estimate_microusd"] += row["estimated_microusd"] or 0
    if state in ("pending", "uncertain"):
        group[state + "_attempts"] += 1
        group["unresolved_reservations_microusd"] += row["reserved_microusd"]
    group["accounted_microusd"] += row["debit_microusd"] or 0


class ReplyCache:
    """One exclusive executor owns this database. Each committed row is a request or a cache hit."""
    def __init__(self, root, fingerprint, cfg, jobs, *, resume=False, inspect_only=False):
        self.cfg, self.fingerprint = cfg, fingerprint
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.persistence_failed = False
        self.reason = None
        self.policy_stop = None
        self.previous_usage = {}
        self.cached = {}
        self.spent = self.outstanding = 0
        self.policy = cfg.get("spending")
        caps = [Decimal(str(v)) for v in (cfg["max_cost_usd"], self.policy and self.policy["max_usd"]) if v is not None]
        self.cap = int(min(caps) * 1000000) if caps else None
        self.anchor = root.parent / "ledger-progress.json"
        path = root / "requests.sqlite3"
        if resume and not path.is_file():
            raise ValueError("Cannot resume without the durable usage ledger")
        if not inspect_only:
            ensure_dir(root)
        self.db = sqlite3.connect(path.as_uri() + "?mode=ro" if inspect_only else path,
                                  uri=inspect_only, check_same_thread=False)
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            if inspect_only:
                self.db.execute("BEGIN")  # Stable read-only snapshot, including during execution.
            if not resume and not self.db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                if self.anchor.exists():
                    raise ValueError("Refusing to replace existing spending progress with a fresh ledger")
                with self.db:
                    self.db.execute("BEGIN")
                    self.db.execute("CREATE TABLE identity (fingerprint TEXT NOT NULL)")
                    self.db.execute("INSERT INTO identity VALUES (?)", (fingerprint,))
                    self.db.execute("CREATE TABLE progress (generation INTEGER, head TEXT)")
                    self.db.execute("INSERT INTO progress VALUES (0, ?)", (fingerprint,))
                    self.publish_progress(0, fingerprint)
                    self.db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, record TEXT NOT NULL)")
                sync_dir(root)
            if not resume and self.db.execute("SELECT 1 FROM events LIMIT 1").fetchone():
                raise ValueError("Existing accounting history during initialization")
            if self.db.execute("SELECT fingerprint FROM identity").fetchall() != [(fingerprint,)]:
                raise ValueError("Foreign spending ledger")
            self.generation, self.head = self.db.execute("SELECT generation, head FROM progress").fetchone()
            if checked(self.anchor) != self.progress():
                raise ValueError("Spending ledger progress differs from independent run state")
            published_path = root.parent / "usage.json"
            if resume and published_path.exists():
                published = checked(published_path)["ledger_progress"]
                if (published["run_fingerprint"] != fingerprint or published["generation"] > self.generation
                        or (published["generation"] == self.generation and published != self.progress())):
                    raise ValueError("Published usage is ahead of, or foreign to, the restored ledger")
            sequence = self.db.execute("SELECT seq FROM sqlite_sequence WHERE name='events'").fetchone()
            if sequence and self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] != sequence[0]:
                raise ValueError("Missing usage receipts; remaining budget unknown")
            for idx, raw in self.db.execute("SELECT id,record FROM events ORDER BY id"):
                row = self.decode(raw)
                job = row["mode"], row["task_id"]
                if job not in jobs or row["model"] != cfg["models"][row["role"]]["effective"]:
                    raise ValueError("Foreign request receipt")
                if row["state"] == "pending" and not row["transport_started"] and not inspect_only:
                    row.update(state="failed", debit_microusd=0)
                    self.save(row, idx)
                if row["state"] in ("pending", "uncertain"):
                    self.reason = ("Outstanding or uncertain request" if inspect_only else
                                   "Unresolved spending from an interrupted or unaccounted request")
                    self.outstanding += row["reserved_microusd"]
                if row["state"] in ("reply", "refusal", "provider_error"):
                    self.cached[row["key"]] = idx
                if row.get("policy_stop"):
                    self.policy_stop = row["policy_stop"]
                self.spent += row["debit_microusd"] or 0
                if row["provider"] != "mock" and (row["debit_microusd"] or 0) > row["reserved_microusd"]:
                    self.reason = "Charge exceeded frozen request reservation assumptions"
                add_usage(self.previous_usage.setdefault(job, empty_usage()), row)
            if self.cap is not None and self.spent > self.cap:
                self.reason = "Recorded spend exceeds authorization"
            if self.policy_stop:
                self.reason = self.policy_stop
        except BaseException:
            self.db.close()
            raise

    def decode(self, raw):
        row = json.loads(raw)
        checksum = row.pop("sha256")
        if checksum != digest_json(row) or row["run_fingerprint"] != self.fingerprint:
            raise ValueError("Invalid reply or usage receipt checksum")
        return row

    def progress(self):
        return {"generation": self.generation, "head": self.head, "run_fingerprint": self.fingerprint}

    def publish_progress(self, generation, head):
        put(self.anchor, seal({"generation": generation, "head": head, "run_fingerprint": self.fingerprint}))

    def reconcile(self, records):
        for job, record in records.items():
            if record["outcome"] != "awaiting_judge" and record["usage"] != self.previous_usage.get(job, empty_usage()):
                raise ValueError("Terminal checkpoint usage disagrees with ledger receipts")

    def save(self, row, idx=None):
        if self.persistence_failed:
            raise OSError("Ledger persistence failed; manual inspection required")
        raw = json.dumps(seal(row), ensure_ascii=True, allow_nan=False)
        try:
            with self.db:
                if idx is None:
                    idx = self.db.execute("INSERT INTO events(record) VALUES (?)", (raw,)).lastrowid
                else:
                    self.db.execute("UPDATE events SET record=? WHERE id=?", (raw, idx))
                generation = self.generation + 1
                head = digest_json([self.head, idx, raw])
                self.db.execute("UPDATE progress SET generation=?, head=?", (generation, head))
                # Write ahead of SQLite commit. A crash in this short window
                # blocks recovery rather than restoring authorization.
                self.publish_progress(generation, head)
            self.generation, self.head = generation, head
            return idx
        except BaseException:
            self.persistence_failed = True
            self.stopping.set()
            raise

    def pause(self, reason):
        self.reason = self.policy_stop or reason
        self.stopping.set()
        raise SpendingPaused(self.reason)

    def request(self, job, usage, role, model, messages, *, system, max_tokens, tag):
        settings = self.cfg["models"][role]
        provider, name = model.split(":", 1)
        if (model != settings["effective"] or max_tokens != settings["max_output_tokens"]
                or endpoint_identity(provider) != settings["endpoint_identity"]):
            raise ValueError("Request differs from frozen settings")
        check_account(role, settings)
        price = self.policy["roles"][role] if self.policy else {}
        if provider != "mock" and price.get("model") != model:
            raise ValueError("Missing authorization for billable role and model")
        key = digest_json([CACHE_VERSION, self.fingerprint, role, settings,
                           self.cfg["temperature"], self.cfg["seed"], max_tokens, system, messages, tag])
        size = len(json.dumps([system, messages], ensure_ascii=False).encode("utf-8")) + 1024 + 64 * len(messages)
        reserved = estimate(price, size, max_tokens)
        row = dict(run_fingerprint=self.fingerprint, key=key, mode=job[0], task_id=job[1], role=role,
                   requested_model=settings["requested"], model=model, provider=provider,
                   correction=bool(re.search(r"#\d+$", tag)), estimated_input_tokens=size, output_token_cap=max_tokens,
                   transport_started=False,
                   reserved_microusd=reserved, input_tokens=None, output_tokens=None, reported_usd=None,
                   estimated_microusd=None, debit_microusd=None, state="pending", text=None)
        with self.lock:
            if self.reason:
                self.pause(self.reason)
            if key in self.cached:
                saved = self.decode(self.db.execute("SELECT record FROM events WHERE id=?", (self.cached[key],)).fetchone()[0])
                row.update(state="hit", reserved_microusd=0)
                self.save(row)
                usage["hits"] += 1
                if saved["state"] == "refusal":
                    raise llm.Refusal("Recorded provider refusal")
                if saved["state"] == "provider_error":
                    raise ProviderFailure("InvalidProviderResponse")
                return saved["text"]
            if self.stopping.is_set():
                raise InterruptedError("Execution interrupted")
            legacy_limit_reached = self.policy is None and self.cap is not None and self.spent >= self.cap
            if self.cap is not None and (self.spent + self.outstanding + reserved > self.cap or legacy_limit_reached):
                self.pause("Request reservation would exceed remaining authorization")
            idx = self.save(row)
            self.outstanding += reserved
        state = "reply"
        observation = None
        def mark_transport():
            with self.lock:
                if self.policy_stop:
                    self.pause(self.policy_stop)
                if row["transport_started"]:
                    self.pause("Additional transport attempt requires separate authorization")
                row["transport_started"] = True
                self.save(row, idx)

        try:
            backend = llm._BACKENDS[provider]
            options = {"managed": mark_transport} if provider != "mock" else {}
            text, tin, tout, *cost = backend(name, system, messages, max_tokens, **options)
            reported = cost[0] if cost else None
            observation = cost[1] if len(cost) > 1 else None
        except (llm.Refusal, llm.InvalidProviderResponse) as exc:
            state = "refusal" if isinstance(exc, llm.Refusal) else "provider_error"
            observation = getattr(exc, "observation", None)
            text = None
            tin, tout, reported = getattr(exc, "usage", (None, None, None))
        except BaseException as exc:
            with self.lock:
                if not row["transport_started"]:
                    row.update(state="failed", debit_microusd=0)
                    self.outstanding -= reserved
                else:
                    row["state"] = "uncertain"
                    self.reason = self.policy_stop or "Transport or interruption left potentially billed spending unresolved"
                    self.stopping.set()
                self.save(row, idx)
                add_usage(usage, row)
            if not isinstance(exc, Exception) or isinstance(exc, llm.BudgetExceeded):
                raise
            if self.reason:
                raise SpendingPaused(self.reason) from None
            raise ProviderFailure(type(exc).__name__) from None

        with self.lock:
            restriction = settings["isolation"]
            receipt = observation or {}
            if receipt.get("capability_violation"):
                row["policy_stop"] = "Provider capability contradicts deployment approval"
            elif receipt.get("identity_violation") or (provider != "mock" and restriction["deployment_id"] and
                    (receipt.get("served_model") != restriction["required_served_model"]
                     or receipt.get("route") != restriction["required_route"])):
                row["policy_stop"] = "Provider identity contradicts deployment approval"
            if row.get("policy_stop"):
                self.policy_stop = row["policy_stop"]
                state, text = "provider_error", None
            # Invalid usage is unavailable. Retain any other valid observations.
            tin = tin if type(tin) is int and tin >= 0 else None
            tout = tout if type(tout) is int and tout >= 0 else None
            supplied_cost = reported is not None
            try:
                reported = Decimal(str(reported)) if type(reported) in (int, float, str) else None
                if reported is not None and (not reported.is_finite() or not 0 <= reported <= 1000000000):
                    reported = None
            except ArithmeticError:
                reported = None
            estimated = estimate(price, tin, tout) if tin is not None and tout is not None and "basis" in price else None
            debit = micros(reported) if reported is not None else None
            if debit is None:
                if provider == "mock":
                    debit = 0
                elif not supplied_cost and price["basis"] == "token_rates":
                    debit = estimated
            if receipt.get("invalid_token_usage"):
                debit = None
            row["provider_observation"] = observation
            row.update(state=state if debit is not None else "uncertain", text=text, input_tokens=tin, output_tokens=tout,
                       reported_usd=str(reported) if reported is not None else None,
                       estimated_microusd=estimated, debit_microusd=debit)
            self.save(row, idx)  # Atomic raw reply + billing receipt + reservation settlement.
            add_usage(usage, row)
            if debit is None:
                self.pause("Required provider cost or token usage unavailable; spending unresolved")
            self.outstanding -= reserved
            self.spent += debit
            if self.policy_stop:
                self.pause(self.policy_stop)
            self.cached[key] = idx
            if self.cap is not None and self.spent > self.cap:
                self.pause("Recorded spend exceeds authorization")
            if provider != "mock" and debit > reserved:
                self.pause("Charge exceeded frozen request reservation assumptions")
        if state == "provider_error":
            raise ProviderFailure("InvalidProviderResponse")
        if state == "refusal":
            raise llm.Refusal("Recorded provider refusal")
        return text

    def summary(self):
        total, roles, modes = counters(), {}, {}
        for raw, in self.db.execute("SELECT record FROM events"):
            row = self.decode(raw)
            for group in (total, roles.setdefault(row["role"], counters()), modes.setdefault(row["mode"], counters())):
                summarize(group, row)
        for group in [total, *roles.values(), *modes.values()]:
            group["reported_usd"] = (str(group["reported_usd"])
                                     if group["attempts"] > group["missing_reported_cost"] else None)
        for role, group in roles.items():
            model = self.cfg["models"][role]
            group.update(requested_model=model["requested"], effective_model=model["effective"], provider=model["provider"])
        remaining = None
        if self.cap is not None and not (total["uncertain_attempts"] or total["pending_attempts"]):
            remaining = max(0, self.cap - total["accounted_microusd"])
        return {"version": 2, "ledger_progress": self.progress(), "run_fingerprint": self.fingerprint, "effective_cap_microusd": self.cap,
                "remaining_microusd": remaining,
                "stop_reason": self.reason, "total": total, "by_role": roles, "by_mode": modes}
