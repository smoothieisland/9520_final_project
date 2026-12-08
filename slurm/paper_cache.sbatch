#!/bin/bash
# The paper's pipeline (src/normalization_and_splits.py) -> data/processed/paper_panel_h1.npz,
# needed by configs with "pipeline": "paper". Checks the cached panel against the pipeline.
#   sbatch slurm/paper_cache.sbatch
#SBATCH --job-name=vol-paper-cache
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "$(date) host=$(hostname)"
VOL_THREADS=4 ~/venvs/py311_gpu/bin/python src/panel.py --build-paper
VOL_THREADS=4 ~/venvs/py311_gpu/bin/python src/panel.py --h 1 --pipeline paper
echo "$(date) done"
