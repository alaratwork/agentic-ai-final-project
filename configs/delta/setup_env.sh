#!/bin/bash
# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONFIG layer - one-time setup on an ncsa delta login node: two python environments and the weights
# Does: makes a venv for the harness (requirements.txt) and a separate one for vllm, then
#       downloads each fp4 vllm model's weights at the revision pinned in app/models.py,
#       all under $WORK so compute nodes can read them
# Does not: run any model or start a server - vllm_job.sbatch does that on a gpu node
# Reasoning: vllm pins its own torch and openai versions, so it gets its own venv and the
#       harness keeps the versions the pilot ran with. downloading on the login node
#       keeps gpu time for inference only.
#
# check on first login (these differ per cluster and project):
#   module avail python        the python 3.12 module name
#   quota / accounts           the project's /work path and slurm account
#
#   WORK=/work/hdd/<project>/$USER/fp4 VLLM_PIN=<vllm release> bash configs/delta/setup_env.sh

set -euo pipefail
WORK=${WORK:?set WORK to a folder in the project /work space}
VLLM_PIN=${VLLM_PIN:?set VLLM_PIN to the vllm release to install; every record logs it}
PYTHON=${PYTHON:-python3.12}
mkdir -p "$WORK"

# harness - exactly the pinned requirements
"$PYTHON" -m venv "$WORK/harness-venv"
"$WORK/harness-venv/bin/pip" install -q -r requirements.txt

# vllm - its own environment
"$PYTHON" -m venv "$WORK/vllm-venv"
"$WORK/vllm-venv/bin/pip" install -q "vllm==$VLLM_PIN" huggingface_hub

# weights - every vllm model in app/models.py, at its pinned revision
export HF_HOME="$WORK/hf"
PINNED=$("$WORK/harness-venv/bin/python" -c "
from app.models import MODELS
for name, spec in MODELS.items():
    if spec['backend'] == 'vllm':
        if not spec['revision']:
            raise SystemExit('pin a revision for ' + name + ' in app/models.py first')
        print(spec['model'], spec['revision'])")
while read -r hf_id revision; do
    "$WORK/vllm-venv/bin/python" -c "from huggingface_hub import snapshot_download
snapshot_download(repo_id='$hf_id', revision='$revision')"
    echo "downloaded $hf_id at $revision"
done <<< "$PINNED"
