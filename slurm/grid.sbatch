#!/bin/bash
# Main grid (configs/grid.json) on one CPU node: tuning at seed 0, then the other seeds.
#   sbatch slurm/grid.sbatch                       # both phases
#   sbatch --export=ALL,PHASE=seeds slurm/grid.sbatch
# WORKERS x THREADS must equal --cpus-per-task. Resumable: resubmit to continue.
#SBATCH --job-name=vol-grid
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
CONFIG=${CONFIG:-configs/grid.json}
PHASE=${PHASE:-all}
THREADS=${THREADS:-2}
WORKERS=$(( SLURM_CPUS_PER_TASK / THREADS ))
echo "$(date) host=$(hostname) workers=$WORKERS threads=$THREADS phase=$PHASE config=$CONFIG"
~/venvs/py311_gpu/bin/python src/grid_sweep.py "$CONFIG" --phase "$PHASE" \
    --workers "$WORKERS" --threads "$THREADS"
echo "$(date) done"
