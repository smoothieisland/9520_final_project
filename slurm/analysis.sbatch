#!/bin/bash
# Tables, figures and disagreement for a finished grid (reads ~1 GB of saved forecasts).
#   sbatch slurm/analysis.sbatch            # NAME=grid by default
#SBATCH --job-name=vol-analysis
#SBATCH --partition=mit_quicktest
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export VOL_THREADS=4
~/venvs/py311_gpu/bin/python src/grid_analysis.py "${NAME:-grid}"
