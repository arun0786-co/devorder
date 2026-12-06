#!/bin/bash
# cpu test job for ada. from the repo dir:
#   ada-connect submit --push jobs/test.sh
#SBATCH --job-name=devorder-test
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__)"
start=$(date +%s)
python -m pytest -q
rc=$?
echo "pytest exit $rc, $(( $(date +%s) - start )) s"
echo "done $(date)"
exit $rc
