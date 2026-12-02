#!/usr/bin/env bash
# Serve one open-weights model with vLLM on a Babel GPU node and run the
# unreviewed evaluation against it. The solver is local; the judge (and the
# gatekeeper, in ask mode) still go through OpenRouter.
#
#   cd ~/projects/GenAI2026
#   sbatch --gres=gpu:L40S:2 scripts/babel_local_eval.sbatch Qwen/Qwen3.8-27B-FP8
#   sbatch --gres=gpu:L40S:1 scripts/babel_local_eval.sbatch google/gemma-4-E4B-it
#
# Settings (environment variables, all optional):
#   CTX          context window to serve (default 80000 tokens)
#   OUT_TOKENS   solver output limit (default 8000)
#   VLLM_ARGS    extra arguments for `vllm serve` (for example a reasoning parser)
#   MODES TASKS JUDGE GATEKEEPER WORKERS MAX_COST   as in scripts/run_eval.sh
#   VLLM_ENV     environment holding vLLM (default /data/user_data/$USER/envs/blb-vllm)
#
# OPENROUTER_API_KEY must be in the environment at submission, or in the file
# named by BLB_ENV_FILE (default ~/.config/bioloopbench/env). Weights are
# downloaded to node-local /scratch and removed when the job ends. Only counts
# and scores go to the job log.
#SBATCH --job-name=blb-local
#SBATCH --partition=general
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=generated/entry5k-evaluations/logs/local-%j.out

set -u
MODEL=${1:?usage: sbatch scripts/babel_local_eval.sbatch <hugging face repo>}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

ENV_FILE=${BLB_ENV_FILE:-$HOME/.config/bioloopbench/env}
[ -f "$ENV_FILE" ] && . "$ENV_FILE"
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "OPENROUTER_API_KEY is not set (needed for the judge)" >&2
  exit 2
fi

VLLM_ENV=${VLLM_ENV:-/data/user_data/$USER/envs/blb-vllm}
CTX=${CTX:-80000}
OUT_TOKENS=${OUT_TOKENS:-8000}
MODES=${MODES:-symptom_only,full_protocol}
TASKS=${TASKS:-configs/eval_test300.json}
JUDGE=${JUDGE:-openrouter:openai/gpt-6.1-terra}
GATEKEEPER=${GATEKEEPER:-openrouter:anthropic/claude-haiku-5.5}
WORKERS=${WORKERS:-8}
MAX_COST=${MAX_COST:-5}
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
PORT=$((20000 + RANDOM % 20000))

CACHE=/scratch/$USER/blb-hf-$SLURM_JOB_ID
mkdir -p "$CACHE" || { echo "cannot create $CACHE" >&2; exit 2; }
export HF_HUB_CACHE=$CACHE
mkdir -p "$CACHE/tmp" && export TMPDIR=$CACHE/tmp   # vLLM's lock files in the shared /tmp can belong to another user
export VLLM_ENGINE_READY_TIMEOUT_S=3000   # large weights load slowly; the default of 600 s is too short
SERVER_LOG=generated/entry5k-evaluations/logs/local-$SLURM_JOB_ID.vllm.log

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
cleanup() {
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null
  rm -rf "$CACHE"
}
trap cleanup EXIT

echo "$(stamp) job=$SLURM_JOB_ID node=$(hostname -s) model=$MODEL gpus=$NGPU ctx=$CTX out=$OUT_TOKENS modes=$MODES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# shellcheck disable=SC2086
"$VLLM_ENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL" \
    --max-model-len "$CTX" --tensor-parallel-size "$NGPU" --gpu-memory-utilization 0.92 \
    --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' ${VLLM_ARGS:-} > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 360); do   # up to an hour for download and load
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "$(stamp) vLLM exited during start; see $SERVER_LOG" >&2; tail -n 5 "$SERVER_LOG" >&2; exit 3; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "$(stamp) vLLM not ready after an hour" >&2; exit 3; }
echo "$(stamp) server ready"

export OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=local BLB_MAX_OUTPUT_TOKENS=$OUT_TOKENS
.venv/bin/python -m bioloopbench.entrytasks.evaluate --unreviewed --run generated/entry5k --model "openai:$MODEL" \
    --judge "$JUDGE" --gatekeeper "$GATEKEEPER" --task-ids "$TASKS" --modes "$MODES" \
    --workers "$WORKERS" --max-cost-usd "$MAX_COST" ${OUTPUT_ROOT:+--output-root "$OUTPUT_ROOT"}
code=$?
echo "$(stamp) evaluation exit=$code"
exit $code
