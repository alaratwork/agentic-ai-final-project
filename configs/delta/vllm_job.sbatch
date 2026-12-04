#!/bin/bash
# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONFIG layer - one slurm job on ncsa delta or deltaai: serve one fp4 model with vllm, run its episodes
# Does: starts vllm on the node's gpu with the model's pinned revision, tool parser and serve
#       flags from app/models.py, waits until it answers, records the vllm version and gpu
#       name, then runs every fp4 config for that model through run_eval.py on the node
# Does not: install anything or download weights - setup_env.sh does that once per system
# Reasoning: server and episodes on the same node keep requests local and fast. hugging face
#       is set offline, since the weights are already in $WORK/hf, so a job never depends on
#       the network. run_eval.py skips episodes already logged, so a job that runs out of time
#       or is preempted is simply submitted again.
#
# where each model runs (one gpu each):
#   qwen3-8b            delta, --partition=gpuA40x4 (0.5x; gpuA40x4-preempt is 0.25x)
#   gpt-oss-120b        deltaai, --partition=ghx4 (gh200, 96 gb; about 65 gb of weights)
#   mistral-small-3.2   deltaai, --partition=ghx4 (about 55 gb in bf16, too big for an a40)
#
# submit from the repository folder on the cluster, e.g.
#   sbatch --account=<account> --partition=ghx4 --mem=96g \
#          --export=ALL,MODEL=gpt-oss-120b,WORK=<work folder> configs/delta/vllm_job.sbatch
# afterwards copy results/fp4/<model>/ back to the laptop copy of the repository.

#SBATCH --job-name=fp4-vllm
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=06:00:00
#SBATCH --output=fp4-vllm-%j.out

set -euo pipefail
MODEL=${MODEL:?set MODEL to a vllm model name from app/models.py}
WORK=${WORK:?set WORK to the folder setup_env.sh used}
CONFIGS=${CONFIGS:-"configs/fp4/e0.yaml configs/fp4/e1.yaml configs/fp4/e2.yaml configs/fp4/e3.yaml configs/fp4/e4a.yaml configs/fp4/e4b.yaml"}
WORKERS=${WORKERS:-16}
PORT=${PORT:-8000}
ARCH=$(uname -m)
HARNESS="$WORK/harness-venv-$ARCH/bin/python"
VLLM_ENV="$WORK/vllm-venv-$ARCH"
export HF_HOME="$WORK/hf"
export HF_HUB_OFFLINE=1

# settings - first line: id, revision, parser, dtype; then one extra serve flag per line
SETTINGS=$("$HARNESS" -c "
from app.models import MODELS
s = MODELS['$MODEL']
assert s['backend'] == 'vllm' and s['revision'], 'not a vllm model with a pinned revision'
print(s['model'], s['revision'], s['tool_parser'], s['dtype'])
for arg in s.get('serve_args') or []:
    print(arg)")
read -r HF_ID REVISION PARSER DTYPE <<< "$(head -1 <<< "$SETTINGS")"
SERVE_ARGS=()
while IFS= read -r arg; do
    if [ -n "$arg" ]; then SERVE_ARGS+=("$arg"); fi
done <<< "$(tail -n +2 <<< "$SETTINGS")"

# serve - prefix caching reuses an episode's tool list between its model calls
"$VLLM_ENV/bin/vllm" serve "$HF_ID" --revision "$REVISION" --dtype "$DTYPE" \
    --port "$PORT" --seed 0 --max-model-len 16384 --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser "$PARSER" --enable-prefix-caching \
    ${SERVE_ARGS[@]+"${SERVE_ARGS[@]}"} > "vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

# wait - loading the weights takes minutes; give up after 30
for _ in $(seq 1 360); do
    curl -sf "http://localhost:$PORT/health" >/dev/null && break
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vllm exited; see vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vllm did not start; see vllm-$SLURM_JOB_ID.log"; exit 1; }

# record - what served every reply (app/models.py writes these into each record)
export VLLM_BASE_URL="http://localhost:$PORT/v1"
export VLLM_VERSION=$("$VLLM_ENV/bin/python" -c "import vllm; print(vllm.__version__)")
export GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "serving $HF_ID@$REVISION with vllm $VLLM_VERSION on $GPU_NAME (${#SERVE_ARGS[@]} extra flags)"

# run - every fp4 config for this model; finished episodes are skipped on a rerun
for config in $CONFIGS; do
    "$HARNESS" run_eval.py --config "$config" --models "$MODEL" --workers "$WORKERS" --cache cache/fp4
done
