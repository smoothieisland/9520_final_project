#!/bin/bash
# Turnover-penalty experiment, stage 2 (configs/turnover_penalty.json) on one CPU node.
#   sbatch slurm/penalty.sbatch
# WORKERS x THREADS must equal --cpus-per-task. Resumable: resubmit to continue.
#SBATCH --job-name=vol-penalty
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
CONFIG=${CONFIG:-configs/turnover_penalty.json}
THREADS=${THREADS:-2}
WORKERS=$(( SLURM_CPUS_PER_TASK / THREADS ))
echo "$(date) host=$(hostname) workers=$WORKERS threads=$THREADS config=$CONFIG"
~/venvs/py311_gpu/bin/python src/penalty_sweep.py "$CONFIG" --workers "$WORKERS" --threads "$THREADS"
echo "$(date) done"
