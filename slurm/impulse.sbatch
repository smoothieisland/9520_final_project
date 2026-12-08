#!/bin/bash
# Impulse-response surfaces (src/impulse_refit.py) on one CPU node.
#   sbatch slurm/impulse.sbatch                                   # MLP refits + linear + report
#   sbatch --export=ALL,MODEL=lstm,PHASE=refit,THREADS=8 --cpus-per-task=40 --mem=240G \
#          --partition=mit_preemptable --time=16:00:00 slurm/impulse.sbatch
# WORKERS x THREADS must equal --cpus-per-task. Resumable: resubmit to continue.
#SBATCH --job-name=vol-impulse
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=${MODEL:-mlp}
PHASE=${PHASE:-all}
THREADS=${THREADS:-2}
WORKERS=$(( SLURM_CPUS_PER_TASK / THREADS ))
echo "$(date) host=$(hostname) model=$MODEL phase=$PHASE workers=$WORKERS threads=$THREADS"
~/venvs/py311_gpu/bin/python src/impulse_refit.py --phase "$PHASE" --model "$MODEL" \
    --workers "$WORKERS" --threads "$THREADS"
echo "$(date) done"
