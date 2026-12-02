# Evaluation results (1 December 2026)

First full evaluation of BioLoopBench entry tasks: nine models, 300 test tasks,
two settings. A third setting, asking questions, was tested on 100 tasks and did
not help; it is reported separately below.

All runs used the unreviewed pathway (`evaluate --unreviewed`, see
[evaluation-handoff.md](evaluation-handoff.md)). They have not been through the
managed pathway's approvals and should be labelled as preliminary.

## Headline

- **The tasks are hard.** From the symptom alone, the best model puts a correct
  fix first on 32% of tasks. With the whole protocol the best reaches 51%.
- **The protocol helps most models by 10 to 16 points** of top-1 accuracy. The
  exceptions are `gemini-4-carbon` (+26, partly inflated, see Caveats) and
  `claude-haiku-5.5` (+1, no measurable gain).
- **Open-weights models run locally trail the API models** by roughly 10 points
  in symptom-only mode, and less with the protocol.
- **Asking questions does not help.** With up to six questions to a lab
  "gatekeeper", no model beat its own symptom-only score, under three different
  sets of gatekeeper instructions.

## Setup

| | |
|---|---|
| Tasks | 300 test tasks, fixed list in `configs/eval_test300.json` (seed 20261130) |
| Topics | cloning 48, immunostaining 48, PCR 47, western blot 47, sequencing library prep 41, delivery 32, protein 28, CRISPR 9 |
| Source | 122 STAR Protocols articles; Troubleshooting sections removed from what models see |
| Symptom-solved | 69 of the 300 were solved from the symptom alone during task generation; 231 were not |
| Judge | `gpt-6.1-terra`, matching each proposed fix against the reference fixes |
| Answer format | one to three fixes, most likely first |

**Settings**

- **Symptom only:** the model sees only the report of what went wrong. This
  measures prior knowledge.
- **Full protocol:** the model also sees the whole protocol that was followed,
  and names the step the problem relates to.

**Metrics**

- **Top-1 / top-3:** a proposed fix matching a reference fix is ranked first /
  within the first three.
- **Top-1, hard tasks:** top-1 on the 231 tasks that were not symptom-solved.
- **Step accuracy:** the named step matches the reference step (full protocol
  only; about 240 tasks have a step reference).
- An episode that failed (provider error, invalid output) counts as a miss.

With 300 tasks, the margin of error on any single percentage is about ±5 points.

## Main results

Sorted by full-protocol top-1.

| Model | Type | Symptom only top-1 | Symptom only top-3 | Full protocol top-1 | Full protocol top-3 | Step accuracy |
|---|---|---|---|---|---|---|
| `gemini-4-carbon` | API | 24.3% | 48.3% | **50.7%** | **75.0%** | **37.9%** |
| `qwen4-max` | API | 30.3% | **57.3%** | 41.7% | 64.7% | 25.2% |
| `gpt-6.2-sol` | API | 26.7% | 51.7% | 37.7% | 58.0% | 31.1% |
| `gpt-6-luna` | API | 25.0% | 42.3% | 34.7% | 49.0% | 26.2% |
| `gemma-4-31B-it` (FP8) | local | 19.0% | 37.0% | 34.7% | 48.0% | 19.1% |
| `claude-haiku-5.5` | API | **32.0%** | 56.3% | 33.3% | 57.7% | 22.5% |
| `Qwen3.6-35B-A3B` (FP8) | local | 18.7% | 37.7% | 31.3% | 57.0% | 22.9% |
| `gemma-4-E4B-it` | local | 19.0% | 31.0% | 26.7% | 43.0% | 19.7% |
| `LFM3-1.7B` | local | 4.0% | 7.3% | 7.3% | 10.3% | 20.5% |

### Hard tasks, and the gain from the protocol

The gain is full-protocol top-1 minus symptom-only top-1 on the same tasks, with
a 95% interval from a paired bootstrap.

| Model | Symptom only top-1, hard tasks | Full protocol top-1, hard tasks | Gain in top-1 (95% interval) |
|---|---|---|---|
| `gemini-4-carbon` | 13.9% | 43.3% | +26.3 (+19.7 to +32.7) |
| `gemma-4-31B-it` (FP8) | 13.0% | 27.7% | +15.7 (+9.7 to +21.7) |
| `Qwen3.6-35B-A3B` (FP8) | 13.4% | 23.8% | +12.7 (+6.0 to +18.7) |
| `qwen4-max` | 21.2% | 34.6% | +11.3 (+5.0 to +17.7) |
| `gpt-6.2-sol` | 20.3% | 33.3% | +11.0 (+5.0 to +16.7) |
| `gpt-6-luna` | 19.9% | 30.7% | +9.7 (+3.0 to +16.3) |
| `gemma-4-E4B-it` | 16.0% | 23.4% | +7.7 (+1.7 to +13.3) |
| `LFM3-1.7B` | 3.5% | 7.4% | +3.3 (0.0 to +7.0) |
| `claude-haiku-5.5` | 24.2% | 27.3% | +1.3 (−5.0 to +7.3) |

### Episodes completed

| Model | Symptom only | Full protocol | Main cause of failures |
|---|---|---|---|
| `gemini-4-carbon` | 267 | 298 | provider blocked or returned an invalid response |
| `qwen4-max` | 293 | 294 | invalid JSON; output length limit |
| `gpt-6.2-sol` | 299 | 294 | provider errors |
| `gpt-6-luna` | 299 | 294 | provider errors |
| `gemma-4-31B-it` (FP8) | 300 | 300 | none |
| `claude-haiku-5.5` | 297 | 293 | provider content filter |
| `Qwen3.6-35B-A3B` (FP8) | 299 | 300 | output length limit (1) |
| `gemma-4-E4B-it` | 291 | 297 | invalid JSON |
| `LFM3-1.7B` | 118 | 96 | invalid JSON |

## Asking questions (100-task experiment)

In this setting the model sees the symptom and may ask up to six questions of a
"gatekeeper" (`claude-haiku-5.5`) that holds the protocol. It was tested on a
random 100 of the 300 tasks with two solvers, under three versions of the
gatekeeper's instructions:

- **Strict (the original):** one narrow question at a time; facts only; never
  passes on the protocol's notes or warnings; refuses multi-part questions.
- **Relaxed:** answers every part of a question and quotes the protocol word for
  word, notes and warnings included.
- **Balanced:** short factual answers about one step, says what the protocol
  leaves unspecified, never describes a step as done correctly; the solver is
  also told that "followed the protocol" does not clear a step.

Top-1 / top-3 on the same 100 tasks:

| Setting | `gpt-6-luna` | `qwen4-max` |
|---|---|---|
| Symptom only | 32% / 46% | 34% / 57% |
| Ask prompt, zero questions allowed (control) | 29% / 44% | 43% / 62% |
| Ask, strict gatekeeper | 16% / 25% | 32% / 59% |
| Ask, relaxed gatekeeper | 22% / 40% | 36% / 63% |
| Ask, balanced gatekeeper | 22% / 43% | 25% / 58% |
| Full protocol | 41% / 60% | 49% / 67% |

- **No variant beats symptom-only.** Top-3 is level at best; top-1 is usually
  lower.
- **The strict gatekeeper actively hurts.** It gave a usable answer to 41%
  (`gpt-6-luna`) and 29% (`qwen4-max`) of questions; the rest were refused or
  "not recorded".
- **A fully helpful gatekeeper removes the harm but adds no gain.** Relaxed
  answered 99 to 100% of questions.
- **Noise is large at 100 tasks.** The zero-question control differs from
  symptom-only by up to 9 points on identical information, so differences under
  about 10 points here are not meaningful.

**Why asking does not help.** A model (`gpt-6.1-terra`) read each missed ask
transcript and assigned one reason. Counts under the balanced gatekeeper:

| Reason for the miss | `gpt-6-luna` (55 misses) | `qwen4-max` (36 misses) |
|---|---|---|
| Asked about the right step, but the protocol did not record what was asked | 17 | 7 |
| The reply described the relevant step as done in the usual way, so the true cause looked fine | 13 | 11 |
| The reply pointed towards the fix, but the model did not use it | 13 | 8 |
| Never asked about the relevant step | 8 | 6 |
| Proposed fix was right in substance (judge strictness) | 4 | 2 |
| Other | 0 | 2 |

The underlying issue is the task premise: the protocol was "followed as
written", while the reference fix is usually a change to what the protocol says.
Truthful answers about the relevant step therefore read as confirmation that the
step was fine. Making questions useful would need a hidden deviation per task
for the model to discover, which is future work.

## Caveats

- **Preliminary and unreviewed.** See the note at the top.
- **One run per model.** No repeated samples; the ask control suggests run-to-run
  variation of several points.
- **`gemini-4-carbon` symptom-only is understated.** 33 episodes failed on the
  provider side in three attempts and count as misses, so its gain from the
  protocol (+26) is somewhat inflated. On completed episodes only, its
  symptom-only top-1 would be about 27%.
- **Output limits differ.** API models had 16,000 output tokens, except
  `gemini-4-carbon`, which needed 40,000 to finish its reasoning. Local models
  had 8,000 and an 80,000-token context.
- **Local models are quantised** (FP8) where marked, served with vLLM 0.34.0 on
  L40S GPUs.
- **`LFM3-1.7B` mostly failed the output format.** About two thirds of its
  episodes were invalid JSON, so its scores say little about its knowledge.
- **A single judge model** scored everything; it has not been checked against
  human judgement on this set.
- **Step accuracy is low for every model** (19 to 38%) and is not far above what
  the smallest model gets, so it may be measuring step-numbering conventions as
  much as understanding.

## Runs left out

| Model | Reason |
|---|---|
| `claude-sonnet-5.5` | provider content filter returned empty replies for 65% to 83% of episodes |
| `deepseek-v4.1-flash` | 51 full-protocol episodes hit the output limit; dropped rather than rerun |
| `grok-4.7` | stopped at its spending cap partway through full protocol; symptom-only was 29.3% top-1 |
| `Qwen3.8-27B` (FP8, local) | still running when this was written |

## Cost

API spend for everything above, including dropped runs and the ask experiments,
was about $150. Local models cost about $1 each for the judge.

## Where the data is

On Babel, under `~/projects/GenAI2026/generated/`:

- `entry5k-evaluations/unreviewed/<model>/` — main runs (`summary.json`,
  `symptom_only.json`, `full_protocol.json`)
- `entry5k-ask-screen/`, `entry5k-ask-zero/`, `entry5k-ask-relaxed/`,
  `entry5k-ask-balanced/` — ask experiments, with `ask_diagnosis.json` labels

To reproduce: `scripts/run_eval.sh` for API models,
`scripts/babel_local_eval.sbatch <hugging face repo>` for local ones, and
`python -m bioloopbench.entrytasks.ask_diagnose` for the transcript labels. The
gatekeeper variants are selected with `BLB_GATEKEEPER=relaxed|balanced` and the
zero-question control with `BLB_ASK_BUDGET=0`.
