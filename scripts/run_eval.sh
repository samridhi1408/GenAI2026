#!/usr/bin/env bash
# Run the unreviewed evaluation for a list of solvers, one after another.
#
#   scripts/run_eval.sh                       # stage 1: symptom_only and full_protocol, default solvers
#   MODES=ask TASKS=<ids.json> scripts/run_eval.sh "openrouter:<id> 10" ...
#
# Each argument is "<provider:model> <spending cap in USD>". Solvers run cheapest
# first. Re-running resumes from each solver's reply cache, so it is safe to
# start again after an interruption. Only counts and scores are written to the
# log; task content stays in the result files.
#
# BLB_MAX_OUTPUT_TOKENS sets the solver's output limit (default 16000): raise it
# for models that reason at length, lower it for local models with small context.
#
# The OpenRouter key is read from the environment, or from the file named by
# BLB_ENV_FILE (default ~/.config/bioloopbench/env, which should be mode 600 and
# contain a line: export OPENROUTER_API_KEY=...). It is never written anywhere.

set -u
cd "$(dirname "$0")/.."

ENV_FILE=${BLB_ENV_FILE:-$HOME/.config/bioloopbench/env}
[ -f "$ENV_FILE" ] && . "$ENV_FILE"
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "OPENROUTER_API_KEY is not set; put it in $ENV_FILE (see the header of this script)" >&2
  exit 2
fi

PY=${PY:-.venv/bin/python}
DATASET=${DATASET:-generated/entry5k}
TASKS=${TASKS:-configs/eval_test300.json}
MODES=${MODES:-symptom_only,full_protocol}
JUDGE=${JUDGE:-openrouter:openai/gpt-6.1-terra}
GATEKEEPER=${GATEKEEPER:-openrouter:anthropic/claude-haiku-5.5}
WORKERS=${WORKERS:-12}
LOG_DIR=${LOG_DIR:-$DATASET-evaluations/logs}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/run_eval.log
STATUS=$LOG_DIR/status.tsv

if [ "$#" -eq 0 ]; then
  set -- \
    "openrouter:anthropic/claude-haiku-5.5 5" \
    "openrouter:openai/gpt-6-luna 5" \
    "openrouter:deepseek/deepseek-v4.1-flash 6" \
    "openrouter:qwen/qwen4-max 30" \
    "openrouter:openai/gpt-6.2-sol 45" \
    "openrouter:anthropic/claude-sonnet-5.5 45" \
    "openrouter:google/gemini-4-carbon 45"
fi

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

echo "$(stamp) start modes=$MODES tasks=$TASKS judge=$JUDGE gatekeeper=$GATEKEEPER solvers=$#" >> "$LOG"
for run in "$@"; do
  model=${run% *}
  cap=${run##* }
  echo "$(stamp) begin $model cap=$cap" >> "$LOG"
  "$PY" -m bioloopbench.entrytasks.evaluate --unreviewed --run "$DATASET" --model "$model" \
      --judge "$JUDGE" --gatekeeper "$GATEKEEPER" --task-ids "$TASKS" --modes "$MODES" \
      --workers "$WORKERS" --max-cost-usd "$cap" >> "$LOG" 2>&1
  code=$?
  echo "$(stamp) end $model exit=$code" >> "$LOG"
  printf '%s\t%s\t%s\t%s\n' "$(stamp)" "$model" "$MODES" "$code" >> "$STATUS"
done
echo "$(stamp) finished" >> "$LOG"
