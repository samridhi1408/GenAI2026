# Entry5k evaluation handoff

**Ready for offline review. Live evaluation remains blocked.** The managed workflow freezes the ordered cohort, dataset and source hashes, prompts, model settings, protocol views and spending terms. Each run has its own lock, reply cache, usage ledger, gatekeeper episode state and per-task checkpoints. Finalization and transcript verification use local records. Generation and calibration retain their original paths.

## Original data and environment

Use Python 3.10+, Git and a POSIX local filesystem supporting directory locks, atomic rename, directory fsync and SQLite. From the repository root, create a virtual environment and install the dependencies in `requirements.txt`. Hugging Face CLI access is only needed to obtain the archive. The model executor needs no Hugging Face credential. Keep the dataset, archive, provider credentials, evaluations and transcripts accessible only to the research account. Git ignore rules prevent ordinary accidental staging; they do not control filesystem or provider access.

Researchers with access to the private dataset can authenticate locally with a read credential. First look for an existing verified archive. For a new copy:

```sh
umask 077
hf auth login
hf download awhecmu/bioloopbench-entry5k entry5k_full.tar.gz --repo-type dataset \
  --revision 6e48cfa396e4dcf88756ce1cd6e052c28705c383 --local-dir generated/entry5k-archive
```

Verify the compressed file is 82,303,585 bytes and its SHA-256 is `5cc25b8ff8ff556a8635f62fe22a90764f09d83dba0aa978c9cabf4e72047019`. Verify gzip integrity and inspect the entire member list before extraction. Use a fresh private staging directory under `generated/`. Accept only regular files and directories under `entry5k/`; reject absolute, traversal, duplicate, colliding, special or linked paths. Skip validated macOS AppleDouble companions including the root companion. Publish the extracted tree as `generated/entry5k/` only if that destination is absent. Preserve the archive and file inventory. The dataset includes public/private records, protocol exports, archived source XML and original generation artifacts.

## Development workflow

1. Run the offline tests and repository checks from the project root.

   ```sh
   python -m unittest discover -s tests
   python -m bioloopbench.validate
   python -m bioloopbench.validate --repo
   ```

2. Start with synthetic fixtures. To check compatibility with Entry5k locally, prepare a small development prefix. Preparation issues zero provider requests.

   ```sh
   DATASET=generated/entry5k
   python -m bioloopbench.entrytasks.evaluate --prepare-only --run "$DATASET" \
     --model mock:review --split development --limit 2 --modes symptom_only,full_protocol
   ```

   For a proposed comparison, use `--task-ids "$COHORT"` in place of `--limit`, `--model "$SOLVER"` and `--eval-config "$POLICY"`. The manifest is an ordered JSON array of accepted IDs. A positive limit takes a sorted prefix and is for smoke testing. Keep both local inputs in an ignored private directory. Check the exact cohort, preparation warnings, run fingerprint, deployment identities, accounting assumptions and view hashes before approval. Use `--require-clean` for a registered run. Keep held-out tasks sealed during development.

3. Set `RUN` to the exact directory printed by preparation under `generated/entry5k-evaluations/`. The following are the commands for an **authorized** run. Execute starts it once. Resume is only for interrupted or incomplete work after its cause is understood.

   ```sh
   python -m bioloopbench.entrytasks.execution --dataset "$DATASET" --execute "$RUN"
   python -m bioloopbench.entrytasks.execution --usage "$RUN"
   python -m bioloopbench.entrytasks.execution --dataset "$DATASET" --resume "$RUN"
   python -m bioloopbench.entrytasks.finalize --run "$RUN"
   python -m bioloopbench.entrytasks.transcripts --finalized-run "$RUN" --dataset "$DATASET" --n 2
   ```

   Resume validates frozen inputs and skips terminal checkpoints, including recorded failures. It reuses durable replies and preserves an answer awaiting its judge. A partial ask episode reconstructs its prefix in order. Finalization requires execution-finished status, checks every expected checkpoint and its financial evidence, then publishes ordered per-mode results, summary and a hashed completion manifest. Repeating it verifies the existing publication. Transcripts are private. Omit `--dataset` to omit the supplementary dataset records.

## Conditions for any live pilot

- A reviewer must approve the exact account, credential binding, endpoint, requested and served model revision, route and role for every active deployment. Verify text-only operation, disabled retrieval/tools/grounding/automatic routing and provider data handling at account level. Request parameters alone cannot establish these properties. The trusted deployment and reviewed-input registries in `bioloopbench/entrytasks/isolation.py` ship closed. Only reviewed direct OpenAI or Gemini adapters can be admitted. The historical Gemini credential has expired.
- Review the openings and derived protocol views for the exact cohort and authorize their digests. The same sanitized protocol supplies full_protocol and the ask gatekeeper. Preserve legitimate method instructions where they overlap a solution. Retain the numbered substeps, optional procedure and substitution in the first three development overlaps. Review troubleshooting pointers separately from their surrounding instructions. The fourth development overlap (D4) contains a performance sentence whose procedural versus solution role awaits adjudication; retain the passage pending that decision. Five ambiguous headings and three retained source titles still require sign-off. Distinguish navigation, diagnostic captions and paired problem/solution blocks; neutralize article identity while retaining procedural qualifiers. Keep dataset membership and original exports intact.
- Live ask has a separate code-level hold pending team approval. Its original successful gatekeeper answer is free text. Refusals and unavailable responses render fixed local text. The original six-question budget and first three free refusals remain. Excerpt selection, character limits and fact inventories have not been adopted. Keep the same approved gatekeeper and protocol across compared solvers.
- Freeze a positive worker count and explicit spending policy in a separate evaluation JSON. Set `workers`, any role/model revisions, and `spending` with `max_usd`, `max_workers` and exactly the active `roles` (`agent`, `judge`, plus `gatekeeper` for ask). Each paid role needs the exact effective `model`, `basis`, positive `input_usd_per_million` and `output_usd_per_million`, and a `pricing_source_sha256` for the retained pricing evidence. Use verified rates for that deployment. Direct adapters use `token_rates`; support for reported-cost accounting in the ledger does not authorize aggregator routing. Configuration examples and units are in [the evaluation guide](entrytasks.md).
- Start with one worker and a registered development cohort. Inspect coverage, failure stages, raw accounting and verified transcripts before authorizing any larger run. An identity or capability contradiction stops new transport across the run; already-sent requests can still accrue charges. Uncertain usage blocks resume. Inconsistent chat totals or reasoning-token details leave a reservation unresolved even when a provider reports a cost. Accepted reasoning tokens are part of completion usage and are counted once. Local reservations depend on pricing and token assumptions and cannot guarantee an invoice cap.
- A crash after the external ledger progress marker advances but before SQLite commits can leave a permanently blocked run. Preserve both artifacts, consult provider billing and seek separate authorization for any fresh run. Restoring an older SQLite database alone or deleting the progress marker blocks resume. A coordinated rollback of all local evidence can escape detection.

## Interpreting results

New preparations use format 3, checkpoints version 4 and results schema 3. Registered evaluator evidence binds reference-fix IDs, raw step labels, calibration state and budget to the cohort fingerprint. Finalization checks these against matches, both step assessments, observed turns, budget transitions and termination. Each mode reports overall and per-split counts of known true, known false and unknown calibration flags and present, known-empty and unknown step references. Missing and explicit null both mean unknown. The corrected step denominator counts known eligible tasks; inspect metadata coverage alongside it.

Historical all-task accuracy includes failures as misses. The original symptom-filtered metric includes unknown calibration in its historical denominator, and historical step accuracy uses only non-null historical verdicts. Failure-aware metrics and the strict step assessment remain separately named. The strict matcher preserves step/substep and dotted distinctions. Range, compound and descriptive reference labels can leave comparisons unresolved; no range expansion or new accuracy definition is approved. Read existing finalized runs under their recorded schemas and retain their provenance limits. Prepare a fresh run for this version of execution.

## Unreviewed runs

The conditions above apply to the managed pathway. For exploratory results before those reviews are done, `evaluate --unreviewed` sends a cohort straight to the named models:

```sh
python -m bioloopbench.entrytasks.evaluate --unreviewed --run generated/entry5k \
    --model openrouter:<solver id> --judge openrouter:<judge id> --gatekeeper openrouter:<gatekeeper id> \
    --split test --max-cost-usd 50
```

- It skips the deployment registry, the reviewed-input registry and the live `ask` hold. Any provider in `bioloopbench/taskgen/llm.py` works, including OpenRouter and OpenAI-compatible local servers (`openai:<model>` with `OPENAI_BASE_URL`).
- It uses the same cohort validation and the same derived protocol views as a managed run, and accepts `--task-ids`, `--split`, `--limit`, `--modes`, `--workers` and `--output-root`.
- `--max-cost-usd` is required. Only providers that report cost (OpenRouter) count towards it.
- Results go to `<dataset>-evaluations/unreviewed/<model>/`: one file per mode, `cohort.json`, `summary.json` and a reply cache. Repeating the command resumes from the cache. Nothing is written into the dataset.
- Every summary carries `"unreviewed": true`. There is no spending ledger, checkpoint verification or completion manifest. Do not report these numbers as registered results.
- Name `--judge` and `--gatekeeper` explicitly: the archived dataset config names Gemini models whose key has expired. Keep the same judge and gatekeeper across the solvers being compared.
