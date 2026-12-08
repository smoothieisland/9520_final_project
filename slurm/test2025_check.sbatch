#!/bin/bash
# Tests on a GPU node, including the real pretrained weights (none of those should be skipped).
#   sbatch -p <gpu partition> slurm/test2025_check.sbatch
#SBATCH --job-name=t25-check
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source slurm/env_2025.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore -m pytest -q -rs -s tests/test_panel_2025.py tests/test_table_2025.py tests/test_foundation.py
