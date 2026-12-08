#!/bin/bash
# SHAP lag attributions (src/shap_lags.py), replicating Cortesi et al. on CPUs.
#   sbatch --export=ALL,MODELS="linear mlp" --partition=mit_quicktest --time=00:15:00 slurm/shap.sbatch
#   sbatch --export=ALL,MODELS="cnn lstm" slurm/shap.sbatch
# Resumable: runs already in results/shap/runs.jsonl are skipped.
#SBATCH --job-name=vol-shap
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODELS=${MODELS:-"linear mlp cnn lstm"}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "$(date) host=$(hostname) models=$MODELS"
~/venvs/py311_gpu/bin/python src/shap_lags.py --models $MODELS --threads "$SLURM_CPUS_PER_TASK"
echo "$(date) done"
