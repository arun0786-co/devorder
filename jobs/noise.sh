#!/bin/bash
# planned noise test (docs/plan.md addendum 2026-12-12). one gpu per seed pair.
#   ada-connect submit jobs/noise.sh   (array 0-3: seeds 2,3 / 4,5 / 6,7 / 8,9)
#SBATCH --job-name=devorder-noise
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.out

set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
s0=$(( 2 + 2 * SLURM_ARRAY_TASK_ID )); s1=$(( s0 + 1 ))
data=/scratch/arun0786/devorder_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
trap 'rm -rf "$data"' EXIT
mkdir -p "$data" results/noise
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname), seeds $s0 $s1, $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/get_data.py --root "$data" || exit 1
python scripts/run_pilot.py --data "$data" --out results/noise --seeds $s0 $s1 \
  --schedules developmental shuffled late_only clean --device cuda --max-minutes 560
echo "exit $? $(date)"
