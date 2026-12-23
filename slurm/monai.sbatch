#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --job-name=monai_baseline
#SBATCH --output=logs/monai-%j.out
#SBATCH --error=logs/monai-%j.err

# ResUNet-DS with the plain MONAI pipeline, one fold (1-2 h on a modern GPU).
# Usage:  sbatch --export=ALL,FOLD=0 slurm/monai.sbatch   (usually submitted by scripts/slurm_queue.sh)
set -euo pipefail
source slurm/config.sh
FOLD="${FOLD:-0}"
nvidia-smi -L
run_in_container python scripts/monai_baseline.py --fold "$FOLD" --workers 6
