#!/bin/bash
# Retrain the chosen fine-tuned runs and save their weights to results/<name>/weights/.
# One sweep per job; resubmit to resume (saved runs are skipped).
#   sbatch -p mit_normal_gpu -J t25-save-ttm --export=ALL,SWEEP=test2025_ttm slurm/save_finetuned.sbatch
#   (SEEDS=0 by default; SEEDS=0-2 for every seed)
#SBATCH --job-name=t25-save
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source slurm/env_2025.sh; set -e
: "${SWEEP:?set SWEEP=test2025_chronos, test2025_ttm or test2025_timesfm}"
echo "$(date) $(hostname) $SWEEP seeds ${SEEDS:-0}"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to torch'"
python src/save_finetuned.py "$SWEEP" --seeds "${SEEDS:-0}"
