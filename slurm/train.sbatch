#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --job-name=nnunet_train
#SBATCH --output=logs/train-%j.out
#SBATCH --error=logs/train-%j.err
# Add --partition / --qos / a specific GPU type for your cluster here, or pass them on the command line
# (scripts/slurm_queue.sh forwards $SBATCH_ARGS).

# Trains one fold. Usually submitted by scripts/slurm_queue.sh, or by hand:
#   sbatch --export=ALL,FOLD=0,TRAINER=nnUNetTrainerBench,PLANS=nnUNetResEncUNetMPlans slurm/train.sbatch
# Always resumes from the last checkpoint (--c): if the job hits the time limit, submit it again until
# checkpoint_final.pth appears. The benchmark trainers save checkpoint_latest every 10 epochs.
set -euo pipefail
source slurm/config.sh
FOLD="${FOLD:-0}"

OUT="$nnUNet_results/$DATASET_NAME/${TRAINER}__${PLANS}__${CONFIG}/fold_${FOLD}"
if [[ -f "$OUT/checkpoint_final.pth" ]]; then
    echo "Fold $FOLD already completed ($OUT/checkpoint_final.pth)."
    exit 0
fi

nvidia-smi -L
echo "trainer=$TRAINER plans=$PLANS fold=$FOLD epochs=$NNUNET_EPOCHS iters=$NNUNET_ITERS batch=${NNUNET_BATCH_SIZE:-plans}"
# NPZ=1 also saves the validation probabilities (for ensembling; they take a lot of space)
run_in_container nnUNetv2_train "$DATASET_ID" "$CONFIG" "$FOLD" \
    -p "$PLANS" -tr "$TRAINER" --c ${NPZ:+--npz}
