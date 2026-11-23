#!/bin/bash
# Pretrained models on one GPU; give the partition on the command line. Resumable by run.
#   sbatch -p <gpu partition> --export=ALL,CONFIG=configs/test2025_zeroshot.json slurm/test2025_fm.sbatch
#SBATCH --job-name=t25-fm
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source slurm/env_2025.sh; set -e
: "${CONFIG:?set CONFIG=configs/test2025_....json}"
echo "$(date) $(hostname) $CONFIG"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
retry_errors "$CONFIG"
python src/grid_sweep.py "$CONFIG" --phase all --workers 1 --threads 4
