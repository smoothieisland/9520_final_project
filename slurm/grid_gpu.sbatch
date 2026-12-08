#!/bin/bash
# Sequence-model grid on GPUs (default configs/grid_paper_seq_lstm.json; set CONFIG for the CNN): tuning at seed 0, then the other seeds.
#   sbatch slurm/grid_gpu.sbatch                          # both phases
#   sbatch --export=ALL,PHASE=seeds slurm/grid_gpu.sbatch
# One worker per GPU (PER_GPU=2 shares each GPU between two). Preemptable: Slurm requeues the
# job, and the sweep skips finished tasks, so only the fits in progress are lost.
#SBATCH --job-name=vol-grid-seq
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
CONFIG=${CONFIG:-configs/grid_paper_seq_lstm.json}
PHASE=${PHASE:-all}
PER_GPU=${PER_GPU:-1}
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
WORKERS=$(( NGPU * PER_GPU ))
THREADS=$(( SLURM_CPUS_PER_TASK / WORKERS ))
echo "$(date) host=$(hostname) gpus=$CUDA_VISIBLE_DEVICES workers=$WORKERS threads=$THREADS phase=$PHASE config=$CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
~/venvs/py311_gpu/bin/python src/grid_sweep.py "$CONFIG" --phase "$PHASE" \
    --workers "$WORKERS" --threads "$THREADS" --gpus
echo "$(date) done"
