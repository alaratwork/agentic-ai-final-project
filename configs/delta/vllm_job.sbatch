#!/bin/bash
# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONFIG layer - one slurm job on ncsa delta: serve one fp4 model with vllm and run its episodes
# Does: starts vllm on the node's gpu with the model's pinned revision and tool parser,
#       waits until it answers, records the vllm version and gpu name, then runs every fp4
#       config for that model through run_eval.py against the local server
# Does not: install anything or download weights - setup_env.sh does that once on a login node
# Reasoning: server and episodes on the same node keep requests local and fast; the
#       results and cache go to the repo folder the job runs in, and run_eval.py skips
#       episodes already logged, so a preempted or timed-out job is simply resubmitted.
#
# check on first login: the slurm account (`accounts`), the partition (`sinfo`), the
# /work path (`quota`). on deltaai (arm gh200 gpus) the vllm venv must be built there too.
#
#   sbatch --account=<account> --export=ALL,MODEL=qwen3-8b,WORK=<work folder> configs/delta/vllm_job.sbatch
#   (gpt-oss-120b: run on deltaai, or add EXTRA_VLLM_ARGS from the smoke test)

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
EXTRA_VLLM_ARGS=${EXTRA_VLLM_ARGS:-}
export HF_HOME="$WORK/hf"
HARNESS="$WORK/harness-venv/bin/python"

# settings - the model's id, revision, parser and dtype, from app/models.py
read -r HF_ID REVISION PARSER DTYPE < <("$HARNESS" -c "
from app.models import MODELS
s = MODELS['$MODEL']
assert s['backend'] == 'vllm' and s['revision'], 'not a vllm model with a pinned revision'
print(s['model'], s['revision'], s['tool_parser'], s['dtype'])")

# serve - prefix caching reuses an episode's tool list between its model calls
"$WORK/vllm-venv/bin/vllm" serve "$HF_ID" --revision "$REVISION" --dtype "$DTYPE" \
    --port "$PORT" --seed 0 --max-model-len 16384 --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser "$PARSER" --enable-prefix-caching \
    $EXTRA_VLLM_ARGS > "vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

# wait - loading the weights takes minutes; give up after 30
for _ in $(seq 1 360); do
    curl -sf "http://localhost:$PORT/health" >/dev/null && break
    sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vllm did not start; see vllm-$SLURM_JOB_ID.log"; exit 1; }

# record - what served every reply (app/models.py writes these into each record)
export VLLM_BASE_URL="http://localhost:$PORT/v1"
export VLLM_VERSION=$("$WORK/vllm-venv/bin/python" -c "import vllm; print(vllm.__version__)")
export GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "serving $HF_ID@$REVISION with vllm $VLLM_VERSION on $GPU_NAME"

# run - every fp4 config for this model; finished episodes are skipped on a rerun
for config in $CONFIGS; do
    "$HARNESS" run_eval.py --config "$config" --models "$MODEL" --workers "$WORKERS" --cache cache/fp4
done
