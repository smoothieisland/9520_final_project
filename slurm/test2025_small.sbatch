#!/bin/bash
# Baselines, and linear and MLP with AdamW and all four losses (CPU). Resumable.
#SBATCH --job-name=t25-small
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source slurm/env_2025.sh; set -e
CONFIG=${CONFIG:-configs/test2025_small.json}; THREADS=2
retry_errors "$CONFIG"
python src/grid_sweep.py "$CONFIG" --phase all --workers $(( SLURM_CPUS_PER_TASK / THREADS )) --threads $THREADS
