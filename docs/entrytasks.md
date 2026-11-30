# Entry tasks

`bioloopbench/entrytasks/` builds one troubleshooting task from each qualifying troubleshooting entry of a STAR Protocols article. It replaces the sibling-cause design in `bioloopbench/taskgen/` (see `docs/taskgen.md`), which lost almost all of its input to the requirement for three or more rival causes per task. It reuses that package's corpus stage, model client, grounding checks and run store.

## What a task is

The agent is told what went wrong in an experiment. It may ask a limited number of questions about how the experiment was carried out, then submits a ranked list of up to three fixes. A fix is correct when it matches one the authors report for that entry.

Nothing the agent sees or is scored against is invented by a model, except paraphrases, which are checked against the source.

## Where each part comes from

| Part | Source | Check |
|---|---|---|
| Context and problem (the opening) | Paraphrased from the entry and protocol | Problem quote must string-match the entry; no run of more than `max_shared_run_words` words shared with the article; auditor confirms it is supported, observable at the bench, does not give the fix away and does not identify the article |
| Reference fixes | The entry's own solution text | Each fix carries a verbatim quote that must string-match the entry; auditor keeps only fixes that are supported and concrete |
| Step references | Step numbers the entry mentions | Each must appear in the entry text |
| Answers to the agent's questions | Gatekeeper model reading the protocol text only | Managed runs supply the verified protocol view and replay within an episode. Successful reply disclosure is under review. |

## Stages

1. **corpus** — shared with `taskgen`: search Europe PMC, split by `test_cutoff_date`, sample, download and parse. A seed topic only decides which articles are sampled.
2. **extract** — the generator turns every entry into a task or sets it aside with a reason code (`not_observable`, `no_concrete_fix`, `other`). Deterministic checks run first; then the auditor reviews each draft. A task ends `extracted` or `rejected`.
3. **calibrate** — two checks per extracted task:
   - *Judge sanity:* the judge must match a paraphrase of every reference fix to that fix and a deliberately vague piece of advice to none. Otherwise the task is rejected (`judge_cannot_score`).
   - *Symptom-only baseline:* the solver answers from the opening alone, `symptom_only_samples` times. The result is recorded, not used to reject. A task solved at rank 1 in at least two thirds of samples is flagged `symptom_solved`.

`funnel.json` counts every outcome, skip code, rejection reason and failure type.

## Running

```sh
python -m bioloopbench.entrytasks.pipeline --config configs/entrytasks.json --out generated/pilot1 --topics cloning
```

`--stages` selects stages. Model replies are cached under the run directory, so re-running resumes. API keys are described in `docs/api-keys.md`; note the expiry date of the Gemini key there.

Run layout:

```
<run>/
  corpus/xml/                    cached article XML
  topics/<topic>/articles.json   sampled articles and their split
  topics/<topic>/entries.json    task ids produced from this topic's articles
  protocols/<pmcid>.txt          protocol text the gatekeeper answers from
  private/<task_id>.json         full record: fixes, quotes, provenance, audit, calibration
  public/<task_id>.json          what an evaluated agent may see
  facts/<task_id>.json           gatekeeper answers already given, replayed on repeat questions
  results/<model>/               legacy executor episodes, scores and summary
  funnel.json                    counts of what was kept and rejected, and why
```

`private/` holds the answers and must not be given to an evaluated agent.

## Preparing an evaluation

With the entry-task dataset already available locally, prepare its test cohort using:

```sh
python -m bioloopbench.entrytasks.evaluate --run generated/entry5k --model mock:audit --split development --limit 3 --prepare-only
```

`--prepare-only` validates the dataset and writes `run.json` and `cohort.json` without model calls.
The default output is a unique directory under the dataset's sibling `<dataset-name>-evaluations/`.
Use `--output-root` to select a different parent outside the dataset. Each invocation creates a new run.

The default cohort is the test split in public filename order. A positive `--limit` takes a prefix.
Alternatively, `--task-ids` accepts an ordered JSON array. A single-split manifest implies that split.
A mixed manifest requires explicit `--split all`. Limits and manifests are mutually exclusive.

The evaluator loads the dataset config and accepts optional `--eval-config` JSON with
`workers`, `max_cost_usd`, `models` (judge and gatekeeper overrides), `model_revisions`, and optional explicit `spending` authorization.
A revision is the full provider-prefixed, version-specific model identifier to send for
`agent`, `judge`, or `gatekeeper`. Provider support and resolution require independent verification.
Use `--require-clean` to require verifiable clean Git state. Metadata records source hashes,
input file hashes, the manifest hash, the effective settings and missing provenance warnings.
The dataset fingerprint covers indexed records and selected protocols. Keep the original archive checksum separately.

The CLI prints the prepared run directory and prepared status. It writes the ordered cohort,
run metadata, and XML-derived views for selected articles with archived XML. Preparation
performs no model calls. The legacy evaluator accepts only local scripted active roles.

## Executing and resuming a prepared run

The separate execution CLI takes the immutable preparation directory and its local dataset.
Use the first command to start a version 2 preparation and the second to recover an interruption.

```sh
python -m bioloopbench.entrytasks.execution --dataset "$DATASET" --execute "$PREPARED_RUN"
python -m bioloopbench.entrytasks.execution --dataset "$DATASET" --resume "$PREPARED_RUN"
```

Execution and resume verify the run fingerprint, ordered cohort, source and prompt hashes,
Git commit, clean-checkout requirement where selected, dataset fingerprints, effective
settings and endpoint identity before dispatch. Workers use the same input bytes that
passed verification. Version 1 preparations require fresh preparation under the current
code. Preserve old runs for provenance. These SHA-256 checks detect accidental changes.
They rely on trusted local storage and do not authenticate changes by someone able to rewrite all hashes.

The executor holds an exclusive POSIX advisory lock on the run directory. Use a local
filesystem that supports directory locking, atomic rename and directory fsync. The lock
releases on process exit. `run.json` and `cohort.json` stay unchanged. Until the first
execution, the state is `prepared`. After that, read `execution.json` for the current state.
An interrupted process leaves `incomplete`, or `running` after an abrupt exit. Explicit
resume accepts either once the lock is available. `execution-finished` means every task
has a terminal checkpoint, including committed failures. The ordered checkpoint list follows
the frozen mode order and then cohort order. Execution produces no aggregate scores or
verified transcripts.

Each run stores raw responses under `reply_cache/`. Its versioned key covers the run
fingerprint, role, provider and model settings, endpoint identity, token cap, system text,
ordered messages and request tag (including JSON correction attempts). Identical judge
requests reuse their first reply within a run. Generation and calibration caches and
historical facts are never opened by this pathway. Treat the entire run directory as private.

For each ask attempt the existing gatekeeper starts in a new directory under the run's
`facts/`. Within that attempt its usual question normalization, replay and refusal rules
apply. On restart, the solver loop replays durable raw replies from the beginning in
message order. Each question sees only the exchanges preceding it. A fact file left by a
killed worker is never opened by its replacement. The proposed live comparison policy uses
fresh independent state in each run and the same gatekeeper model, prompt and protocol
across evaluated models. **Final live use requires team approval.**

Each `checkpoints/<mode>/<task_id>.json` contains a schema version, checksum, run
fingerprint, task and mode, episode with ranked fixes if available, score when available,
outcome, failure stage and error type, request and cache-hit counts, and available token
counts and reported cost. Writes use a same-directory temporary file, fsync, atomic replace
and directory fsync. An `awaiting_judge` checkpoint already contains the complete solver
answer. Resume continues directly with scoring. Missing checkpoints start the episode
from its first turn using the run's durable replies. Resume skips `completed`,
`model_failure` and `infrastructure_failure` checkpoints. A judge failure retains the
answer and a null score. A solver response without a final answer keeps the legacy
zero-score behavior when the episode runner returns that response. Backend or transport
exceptions record their type. Local storage errors interrupt execution and preserve
previously published checkpoints.

## Spending authorization for managed execution

Preparation can still validate a dataset without authorizing spend. Executing any
active non-mock role requires an explicit `spending` object in the preparation
`--eval-config`. The generation config's `max_cost_usd` alone grants no authorization.
All three roles are active for ask mode. Other modes use only agent (the solver)
and judge. The approved role keys must match the active set and each approved
model must equal its effective, revision-qualified identifier. The preparation
fingerprint also binds endpoint identity, concurrency, prices and transport settings.

This **simulated** override illustrates a symptom-only run with a scripted judge.
The price-source digest stands for a locally retained, dated pricing record that
identifies the provider, model revision, currency and applicable tiers. Replace
the example digest and prices with reviewed evidence before authorizing a run.

```json
{
  "workers": 2,
  "models": {"judge": "mock:judge"},
  "spending": {
    "max_usd": "0.050000",
    "max_workers": 2,
    "roles": {
      "agent": {
        "model": "openai:inventory",
        "basis": "token_rates",
        "input_usd_per_million": "1",
        "output_usd_per_million": "2",
        "pricing_source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "judge": {"model": "mock:judge"}
    }
  }
}
```

Both rates are positive USD per million tokens. The USD authorization supports
six decimal places. Workers must fit the authorization. The effective cap is
the smaller of the explicit authorization and any frozen legacy threshold.
There is no budget top-up on resume. Mock-only execution requires no spending
authorization. A mock role in a mixed execution must still be named explicitly.

OpenAI-compatible, OpenRouter and Gemini transports support `token_rates`.
This policy uses a valid provider USD charge when supplied, including explicit
zero. Otherwise it reconciles from both reported token counts and the approved
rates. Gemini includes reported thought tokens with its candidate count.
OpenRouter also supports `reported`, which requires a returned USD charge.
Both policies require prices for admission. Missing or malformed required usage
leaves the charge unresolved. Anthropic managed live dispatch is unsupported:
the existing SDK adapter omits cache pricing categories and uses SDK retries.
The direct Gemini credential stop date remains enforced.

### Admission, interruption and reporting

Each solver turn, gatekeeper query or judge call invokes the JSON client once.
Each malformed answer may trigger up to two additional requests with the failed
reply and correction instructions appended. Each initial or correction request
gets its own cache lookup and, on a billable miss, its own reservation.
Managed live HTTP performs a single transport attempt with redirects disabled.
A failed transport that might have been billed pauses the run. Generation and calibration retain their previous caches and transports.
REST can attempt a call up to eight times and the Anthropic SDK has five retries.
Their threshold checks use previously reported cost and omit in-flight requests.

For admission the input estimate is the UTF-8 byte length of the JSON-serialized
system text and messages, plus 1,024 tokens and 64 tokens per message for framing.
Output uses the full role-specific request cap. Multiply each quantity by its
approved USD-per-million rate, sum, and round upward to whole **micro-USD**
(one millionth of a dollar). With simulated rates of 1 and 2, an estimate of
2,000 input tokens and a 16,000 output cap reserve 34,000 micro-USD. With
50,000 authorized, a second such reservation cannot fit while the first is open.

Under a lock the executor checks reconciled debits plus outstanding reservations
plus the proposed reservation against the cap. It commits admission before
dispatch and records transport start immediately before opening the HTTP request.
After admission denial it stops admitting new misses. Already admitted requests
may finish and reconcile. A later explicit resume can proceed if released
reservations leave sufficient room. When the response is available, the raw reply
(or refusal) and usage settle in one synchronous SQLite transaction in
`reply_cache/requests.sqlite3`. Cache replay records a hit with no new debit.

When actual cost is missing, the token-rate policy requires both observed counts.
A valid estimate is kept separate from a reported charge; each debit is rounded
upward to micro-USD. A charge exceeding the request reservation or run cap
pauses further dispatch even if it is known. A crash after transport start but
before settlement leaves a pending reservation. A transport failure or incomplete
billing response leaves an uncertain one. Resume blocks on either case. A pending
admission without a transport-start marker can be released, since dispatch follows
the committed marker. A hard exit in the gap immediately after the marker is
conservatively treated as possibly billed. No automated billing reconciliation
or manual override is included. Budget stops leave execution incomplete and
preserve published checkpoints, without recording a scientific miss.

After completion or a handled interruption, read `usage.json` in the run directory.
To inspect the durable ledger during execution or after an abrupt exit, use:

```sh
python -m bioloopbench.entrytasks.execution --usage "$PREPARED_RUN"
```

The report groups observations by role (including requested/effective model and
provider) and mode. Each ledger event also identifies the task. Counts distinguish
initial logical invocations (including replay), correction lookups, uncached
initial/correction admissions, transport starts, and cache hits. A transport start
measures a local attempt; delivery and invoicing are only known to the provider.
Count subtotals of input and output tokens alongside their missing-count fields.
`reported_usd` sums available provider reports and is null when none exist.
`token_rate_estimate_microusd` sums estimates from observed tokens. These two
figures may cover the same request. Use `accounted_microusd` for reconciled
debits, with unresolved reservations shown separately. Remaining spend is null
while any pending or uncertain spending exists. Checkpoint usage contains known
subtotals and missing-count fields; the ledger also covers interrupted tasks.
Raw reply and usage storage is private. Finalized accuracy artifacts are independent
of this report. Prior preparations require their frozen execution code; historical
finalized artifacts remain readable without creating a ledger.

The authorization bounds local admission under the supplied assumptions.
Tokenizer differences, hidden reasoning, provider wrappers, cache or routing
tiers, per-request minimums, price changes, upstream retries and delayed or
incorrect cost reports can make an invoice exceed the estimate. Confirm model
and endpoint pricing evidence before live use, and compare pilot receipts with
the provider's billing records before extrapolating.

## Finalizing results offline

After execution finishes, publish the results with the local run directory.

```sh
python -m bioloopbench.entrytasks.finalize --run "$PREPARED_RUN"
```

Under the executor's exclusive lock, finalization verifies the frozen preparation and
ordered cohort, the execution-finished index, and every terminal checkpoint. It checks
the episode identity, recorded turns, available score, and failure state. Checkpoints from version 2 onward
carry the validated evaluator-only `symptom_solved` flag, with the original
default of false for an absent flag. Version 1 checkpoints lack this information and
cannot support checkpoint-only finalization. They remain intact.

The finalizer writes `results/<mode>.json` for each requested mode and `results/summary.json`.
Each mode array follows frozen cohort order. Both managed result schemas retain the
`episode` and `score` fields and adds the checkpoint version, run fingerprint, mode,
task ID, symptom flag, outcome, failure stage, error type, usage and `score_status`.
A judged final answer has status `judged`. A model failure with the legacy no-answer
score has `no_answer_miss`. A missing score has `unavailable` and JSON null. Ranked
answers and observed turns survive judge and gatekeeper failures where available.

Each summary mode retains the existing metrics and adds a `coverage` object.

- `expected_tasks` is the frozen cohort size. `terminal_checkpoints` is the verified row count.
- `valid_final_answers` counts completed solver answers, including answers whose judge failed.
- `successfully_scored_episodes` counts final answers with a judge score, including a judged miss.
- `model_failures` and `infrastructure_failures` count disjoint terminal outcomes.
- `judge_failures` counts either failure outcome at the judge stage and overlaps with valid final answers.
- `unscored_episodes` counts tasks without a judged final answer. `missing_scores` counts null scores.
  Their difference counts the stored legacy no-answer misses.

Successfully scored episodes plus the two failure outcomes equal the terminal checkpoint
count. Valid final answers equal successfully scored episodes plus judge failures.
For legacy aggregate compatibility a null score contributes a miss, zero questions and
no step observation. A judge failure therefore contributes zero to the legacy completed
count even when its row retains the solver answer. The per-task record preserves the
observed question count and the null score. All attempted tasks remain in the top-1
and top-3 denominators. The symptom-filtered and step denominators follow the existing
`summarise` implementation.

The finalizer writes the sealed `results/completion.json` last in a private staging
directory and publishes the whole result directory with one same-filesystem rename.
The manifest records finalization time in UTC, run identity, schema version, ordered
modes, exact row counts, cohort and execution-index digests, aggregation and finalizer
source hashes, and byte-level SHA-256 hashes of all result artifacts. The execution
record retains `execution-finished`; a verified completion manifest establishes
`finalized`. Repeating finalization verifies an existing publication without replacing
it. A conflicting or partial published directory is rejected. A process killed before
publication may leave a private staging directory that subsequent attempts ignore.

## Reviewing transcripts

```sh
python -m bioloopbench.entrytasks.transcripts --finalized-run "$PREPARED_RUN" --n 8
python -m bioloopbench.entrytasks.transcripts --finalized-run "$PREPARED_RUN" --dataset "$DATASET" --n 8
```

The first form needs only the run. The optional dataset supplies the opening and private
reference fixes for selected tasks after their original private-file hashes have been checked.
The reader verifies the manifest and exact artifact set, hashes every result, and compares
all ordered mode rows and summaries with the terminal checkpoints before rendering.
It labels missing judge scores and partial exchanges explicitly. Subset-mode runs are supported.

The reviewer file is `ask_transcripts.md` in the run directory, outside the immutable
results. Each invocation atomically replaces this private reviewer file. Git ignores
both the filename and managed run directories. Legacy `--run DATASET --model MODEL`
still reads historical results and labels their provenance unverified. Verification uses
local SHA-256 consistency checks on a trusted POSIX filesystem. A party with write access
to every input could replace records and recompute their hashes.

## Evaluation modes and scores

| Mode | What the agent gets |
|---|---|
| `ask` | The opening, and up to `question_budget` questions to the gatekeeper |
| `full_protocol` | The opening and the whole protocol; also asked which step the problem relates to |
| `symptom_only` | The opening alone (prior-knowledge and memorisation baseline) |

Scores per episode: rank of the first proposal that matches a reference fix (`top1`, `top3`), number of distinct reference fixes recovered, questions asked, and step accuracy (only in `full_protocol` mode, only for tasks with a step reference). Rates are over all tasks attempted, so an episode that errors counts as a miss. Summaries report `top1` both over all tasks and excluding `symptom_solved` tasks.

Refused questions do not use up the budget until `MAX_REFUSALS` is passed, after which each one does.

### Historical pilot measures

The original summary field names and calculations remain available in every mode.
`n` counts all attempted tasks. `top1` and `top3` divide hits by `n`.
`top1_excluding_symptom_solved` divides top-1 hits among tasks with the frozen flag
false by `n_excluding_symptom_solved`. The mean question count also divides by `n`.
For these summaries a missing score contributes zero hits, zero questions and no
completed episode. The per-task record can still contain a complete solver answer.
A returned no-answer miss keeps its recorded question count. Historical `step_accuracy`
averages only non-null `score.step_correct` values, with denominator `n_step_scored`.
It uses the original lowercase, punctuation-stripping comparison after fix judging.
It may count malformed predictions and omit predictions from judge failures.
The original empty filtered and step denominators give null.

### Failure-aware fix metrics

Managed results schema 2 adds `failure_aware` per mode. Each rate stores its
`numerator`, `denominator` and `value`. An empty denominator gives a null value.
The following definitions use the top-1 or top-3 hits from the unchanged judge
decisions. A judged miss contributes zero hits.

- `top{1,3}_excluding_infrastructure_failures` uses every task except infrastructure
  failures, regardless of where the infrastructure failed. A solver model failure is
  a failure to return a valid answer. If any remaining task failed at the judge or
  gatekeeper, the exact hit count across this population is unknown. The denominator
  is retained and the numerator and value are null. `unresolved_non_infrastructure_outcomes`
  counts these supporting-model failures.
- `top{1,3}_excluding_infrastructure_and_support_failures` divides confirmed hits by
  judged answers plus solver model failures. Solver refusals, exhausted malformed-response
  retries and no-answer outcomes stay in this denominator. Judge and gatekeeper failures
  of either kind are excluded.
- `top{1,3}_among_judged` divides confirmed hits by successfully judged final answers.
- `valid_final_answer_coverage` divides valid solver answers by all expected tasks.
  A judge failure can still contribute a valid answer. `successful_scoring_coverage`
  divides successfully judged final answers by all expected tasks.
- `failures_by_stage` cross-tabulates `agent` (solver), `gatekeeper`, and `judge` by
  `model_failure` and `infrastructure_failure`. Each terminal failure occupies one cell.
  Ordinary gatekeeper actions within a continuing episode follow the existing protocol.

Within a dataset, intersect verified task IDs across mode files using the desired
row-level inclusion criterion. For a paired judged comparison use `score_status == "judged"`
in every compared mode. Keep the dataset fingerprint, model and run identity with the
intersection. Conditional accuracy can change simply because the included tasks change.

### Corrected full-protocol step measures

Checkpoint schema 3 records `step_evaluation` independently of the fix judge. It
contains the original reference labels, their normalized keys, the prediction key and
status, and nullable correctness. The raw prediction remains in the episode. A complete
solver answer is assessed before the pending-judge checkpoint is saved. A judge failure
therefore preserves a usable step prediction. Use `outcome` and `failure_stage` to
distinguish an absent prediction during an infrastructure failure from an omitted step in
an otherwise valid answer. Other modes carry a null step assessment.

A task is eligible if it has at least one reference step. In `corrected_step`,
`eligible_tasks` counts these tasks, `valid_predictions` counts eligible tasks with a
syntactically valid predicted label, and `confirmed_correct` counts matches to at least
one supported reference label. `accuracy_all_eligible` divides correct predictions by all
eligible tasks, including infrastructure failures and missing or invalid predictions.
`accuracy_valid_predictions` divides correct predictions by eligible tasks with valid
predictions. `prediction_coverage` divides valid predictions by eligible tasks.
An omitted or invalid prediction contributes no success to all-eligible accuracy and
has null per-task correctness. A comparable, valid, nonmatching prediction has false
correctness.

The strict matcher accepts a nonnegative JSON integer or a single ASCII numeric label
with optional dotted numeric components and an optional single letter suffix. It trims
outer whitespace, permits a case-insensitive “Step” prefix followed by space or tab,
a single terminal period, and parentheses around a suffix letter. Digit strings,
including leading zeros, and hierarchy separators are preserved. Thus “Step 4.” matches
“4” and “4(b)” matches “4b”. “4.1” differs from “41”, and “4b” differs from “4”.
Null and blank predictions are missing. Floats, booleans, arrays, objects, ranges,
alternatives and free text are invalid predictions. The matcher makes no fuzzy or
parent-step inferences.

A valid prediction that matches no recognized reference, when any reference has an
unsupported form, has unresolved correctness. Such cases are counted in
`unresolved_comparisons`. Both exact accuracy numerators and values are then null,
with denominators, confirmed-correct count and coverage still reported. The repository
has simple numbered fixtures and extraction examples such as “3b”. Development review found range, compound and descriptive labels outside this grammar. The strict matcher remains unchanged.

### Private judge evidence and schema compatibility

For new managed runs `judge_decisions` preserves each accepted proposal ID, matched
reference ID (or `none`), and the judge's existing rationale string in proposal order.
A missing or non-text rationale is null. An unavailable decision stays null. The
solver and gatekeeper never receive this field. Reviewer transcripts may display it.
All checkpoint, result and reviewer transcript paths remain Git-ignored.

Checkpoint schema 3 produces results schema 2, which records the metric reporting
source hash in the completion manifest. Uniform schema 2 checkpoints continue to
produce or verify their original schema 1 results. They lack the new step and judge
evidence. Finalization rejects mixed schemas and preserves existing publications.
Historical transcripts and scripted legacy fixtures remain readable.
No result migration or additional judge call is needed to read historical results.

## Memorisation controls

- The test split holds only articles published on or after `test_cutoff_date`.
- The symptom-only baseline is recorded for every task and reported alongside results.
- Agent-facing text is paraphrased and the auditor rejects openings that identify the article.
- The managed client supplies text without retrieval tools. Provider-side routing and account capability restrictions require independent verification.

## Tests

`tests/test_entrytasks.py` covers extraction checks, the gatekeeper environment, the judge and scoring, the agent loop, calibration, both pipeline stages and evaluation, with scripted model replies. It needs no network or API key.

```sh
python -m unittest discover -s tests
```

## Known limits

- With every role on one model family (as in the current Gemini-only config), the auditor and judge share blind spots with the generator and solver. Use a different family for `auditor` and `judge` when credits allow.
- The legacy threshold relies on provider cost reports. Managed Gemini requests require explicit token rates.
- An article is dropped whole if the generator refuses it or fails the deterministic checks three times.


For new runs, preparation format 3, checkpoint version 4 and results version 3 add registered scoring evidence and metadata coverage. Earlier published results keep their original schemas. See the [evaluation handoff](evaluation-handoff.md).

## Release hold and review boundaries

The deployment and reviewed-input registries are empty. Preparation is available offline.
A price or spending authorization cannot approve a deployment. A release reviewer must
verify the exact active role, requested and effective selector, endpoint, account-bound
credential, served revision and account settings before adding a reviewed deployment.
Keep credential verifiers in trusted local provisioning. Record only a nonsecret deployment
identity in run metadata. Verify provider retention, account tools, grounding, web search,
plugins, fallback routing and cross-request state. Recheck after account or deployment changes.
The direct chat-completions and Gemini adapters accept a restricted response shape. The client
cannot observe undisclosed server activity. OpenRouter has selector, workspace-plugin and
routing dependencies and has no approved managed route. Anthropic has no approved managed
billing or capability contract. The provider cost and adapter descriptions above describe
transport support and historical behavior; the release allowlist governs dispatch.

The evaluation view `entry-protocol-v1` uses the archived XML, verifies article identity,
drops top-level and nested sections titled Troubleshooting before flattening, applies the
configured protocol length projection, and redacts literal own DOI, PMCID and PMID. It records
source and view hashes, substitution counts, section removals and heading/title diagnostics.
Both protocol-bearing modes use the same in-memory projection, verified against the frozen
bytes. An export without XML supports scripted fixtures only. The reviewed-input digest binds
the public task, private-record hash, ruleset and article view. Human review is required for
each opening and protocol. Ambiguous headings and retained own titles block live use. A DOI
redaction does not prevent recognition from method text, bibliographic clues or external
prior knowledge. Directly duplicated solution evidence in method sections requires adjudication.
Reference overlap alone never removes a method or changes cohort membership.

Refusals and unavailable answers return fixed local text on first observation and replay.
The existing consumed-question rules apply. Successful replies are still generated text,
so live ask remains closed. Two alternatives need methodological review:

- **Validated excerpts.** Have the gatekeeper select bounded spans in the verified view.
  The orchestrator renders only exact text at authorized offsets with limits per turn and
  episode. This enforces source fidelity and volume. A model can still select an irrelevant
  or solution-bearing excerpt, combine fragments, or disclose information by its choices.
- **Preapproved facts.** Researchers approve a per-article inventory of atomic facts and
  their canonical renderings before comparison. The gatekeeper selects allowed IDs or returns
  unavailable. Local rendering bounds possible disclosures across the episode. Inventory
  completeness, question-to-fact relevance, ambiguous questions, and fairness across models
  require review. This changes the information available to the ask treatment.

Accounting version 2 commits a separate run-level progress anchor before each ledger mutation
becomes durable. A crash between these writes leaves a detectable mismatch that pauses the
run. Resume checks the anchor, available published high-water mark and terminal checkpoint
usage before dispatch. Financial verification checks final status, all terminal per-task usage,
receipts and the published usage summary before publication or reverification. Completed
outputs bind the usage file hash and ledger head. A coordinated rollback of every local copy
requires an independent external digest or provider billing record to detect. Local admission
is an estimate. Explicit provider errors, partial or empty output, unexpected capability evidence
and unverified finish states cannot produce a judged answer. Available billing evidence is
settled separately. An unaccounted charge leaves spending unresolved.
