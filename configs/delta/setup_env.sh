#!/bin/bash
# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONFIG layer - one-time setup on an ncsa login node: two python environments and the weights
# Does: makes a venv for the harness (requirements.txt) and a separate one for vllm, named
#       by cpu type, then downloads each fp4 vllm model's weights at the revision pinned in
#       app/models.py, all under $WORK so the gpu nodes can read them
# Does not: run any model or start a server - vllm_job.sbatch does that on a gpu node
# Reasoning: vllm pins its own torch and openai versions, so it gets its own venv and the
#       harness keeps the versions the pilot ran with. /work is shared by delta (x86) and
#       deltaai (arm gh200), but a venv built on one cannot run on the other, so run this
#       once on each system's login node; the weights are downloaded once and shared.
#       downloading on a login node keeps gpu time for inference only.
#
# check on first login (these differ per cluster and project):
#   module avail python        a python 3.11 to 3.13 (vllm 0.34.0 needs >= 3.11)
#   quota, accounts            the project's /work path and slurm account
#
#   WORK=/work/nvme/<project>/$USER/fp4 bash configs/delta/setup_env.sh
#   (use /work/nvme: python environments are thousands of small files, and on /work/hdd
#   writing 2,000 small files took 67 s against 1.7 s on nvme, measured 2026-12-06.
#   on the second system add WEIGHTS=0: the weights are shared through /work.)

set -euo pipefail
WORK=${WORK:?set WORK to a folder in the project /work space}
# vllm - 0.34.0 (2026-11-16) has x86_64 and aarch64 wheels, so no container is needed
VLLM_PIN=${VLLM_PIN:-0.34.0}
PYTHON=${PYTHON:-python3.12}
WEIGHTS=${WEIGHTS:-1}
ARCH=$(uname -m)
mkdir -p "$WORK"

# harness - exactly the pinned requirements
"$PYTHON" -m venv "$WORK/harness-venv-$ARCH"
"$WORK/harness-venv-$ARCH/bin/pip" install -q -r requirements.txt

# vllm - its own environment
"$PYTHON" -m venv "$WORK/vllm-venv-$ARCH"
"$WORK/vllm-venv-$ARCH/bin/pip" install -q "vllm==$VLLM_PIN" huggingface_hub

# weights - every vllm model in app/models.py at its pinned revision, without the copies
# the server never loads (weights_ignore); files already present are skipped
export HF_HOME="$WORK/hf"
if [ "$WEIGHTS" = "1" ]; then
    PINNED=$("$WORK/harness-venv-$ARCH/bin/python" -c "
import json
from app.models import MODELS
for name, spec in MODELS.items():
    if spec['backend'] == 'vllm':
        if not spec['revision']:
            raise SystemExit('pin a revision for ' + name + ' in app/models.py first')
        print(spec['model'], spec['revision'], json.dumps(spec.get('weights_ignore') or []))")
    while read -r hf_id revision ignore; do
        "$WORK/vllm-venv-$ARCH/bin/python" -c "import json
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$hf_id', revision='$revision', ignore_patterns=json.loads('$ignore') or None)"
        echo "downloaded $hf_id at $revision"
    done <<< "$PINNED"
fi
echo "ready on $ARCH: $WORK/harness-venv-$ARCH, $WORK/vllm-venv-$ARCH, weights in $HF_HOME"
