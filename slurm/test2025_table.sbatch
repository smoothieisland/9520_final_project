#!/bin/bash
# Combined tables with bootstrap intervals -> results/test2025_tables/
#   sbatch slurm/test2025_table.sbatch test2025_small test2025_zeroshot test2025_chronos ...
#SBATCH --job-name=t25-table
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source slurm/env_2025.sh; set -e
python src/table_2025.py "$@"
