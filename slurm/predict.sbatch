#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --job-name=nnunet_pred
#SBATCH --output=logs/pred-%j.out
#SBATCH --error=logs/pred-%j.err

# Inference with a trained model (ensemble of the 5 folds by default).
# Usage:  sbatch --export=ALL,IN=/path/imagesTs,OUTP=/path/pred,TRAINER=...,PLANS=...[,GT=/path/labelsTs] slurm/predict.sbatch
# IN must contain files in nnU-Net format (CASE_0000.nii.gz). With GT, metrics are computed too.
set -euo pipefail
source slurm/config.sh
FOLDS="${FOLDS:-0 1 2 3 4}"
: "${IN:?Set IN}" "${OUTP:?Set OUTP}"
mkdir -p "$OUTP"
# shellcheck disable=SC2086
run_in_container nnUNetv2_predict -i "$IN" -o "$OUTP" \
    -d "$DATASET_ID" -c "$CONFIG" -p "$PLANS" -tr "$TRAINER" -f $FOLDS
if [[ -n "${GT:-}" ]]; then
    run_in_container python scripts/evaluate.py --gt "$GT" --pred "$OUTP" \
        --dataset_json "$nnUNet_raw/$DATASET_NAME/dataset.json" --out "$OUTP/metrics.csv"
fi
