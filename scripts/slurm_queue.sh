#!/bin/bash
# Benchmark queue for a SLURM cluster. Runs on the LOGIN NODE inside screen/tmux and does no computation: it
# submits one job at a time (sbatch --wait) and resubmits it until the fold is complete (jobs have a time limit and
# training resumes from the last checkpoint). It can be stopped and restarted: completed folds are skipped.
#
#   screen -S bench
#   bash scripts/slurm_queue.sh small     # models that fit in a ~20 GB GPU (MIG slices, consumer GPUs)
#   bash scripts/slurm_queue.sh large     # models that need a >= 40 GB GPU
#
# Cluster-specific sbatch options (partition, QOS, GPU type, time limit) go in SBATCH_ARGS, e.g.
#   SBATCH_ARGS="--partition=gpu --gres=gpu:a100:1 --time=72:00:00" bash scripts/slurm_queue.sh large
#
# Custom entries:  bash scripts/slurm_queue.sh nnUNetTrainerBench:nnUNetPlans monai
#   format trainer:plans[@batch:iterations] or "monai"; FOLDS="0 1" to restrict the folds.
set -uo pipefail
cd "$(dirname "$0")/.."
source slurm/config.sh
FOLDS="${FOLDS:-0 1 2 3 4}"
MAX_RUNS="${MAX_RUNS:-8}"          # max jobs per fold (resubmissions after the time limit)
SBATCH_ARGS="${SBATCH_ARGS:-}"
mkdir -p logs

SMALL=(   # same recipe as the workstation benchmark
  nnUNetTrainerBench:nnUNetPlans
  nnUNetTrainerBench:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_SkelRecall:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_clDice:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_ResUNetDS:nnUNetPlans
  monai
)
LARGE=(   # all at the plans batch size (2; ResEnc L: 3)
  nnUNetTrainerBench_SwinUNETR:nnUNetPlans
  nnUNetTrainerBench_MedNeXtB:nnUNetPlans
  nnUNetTrainerBench:nnUNetResEncUNetLPlans
  nnUNetTrainerBench_MedNeXtM:nnUNetPlans
  nnUNetTrainerBench_MedNeXtL:nnUNetPlans
)

case "${1:-}" in
  small) RUNS=("${SMALL[@]}") ;;
  large) RUNS=("${LARGE[@]}") ;;
  "")    echo "Usage: bash scripts/slurm_queue.sh small|large|<entries...>"; exit 1 ;;
  *)     RUNS=("$@") ;;
esac
[[ -f "$SIF" ]] || { echo "Container not found: $SIF (sbatch slurm/build_container.sbatch)"; exit 1; }
[[ -f "$nnUNet_preprocessed/$DATASET_NAME/splits_final.json" ]] || \
  echo "Note: no splits_final.json yet; nnU-Net will create it on the first training (fixed seed)."

log() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue.log; }

for r in "${RUNS[@]}"; do
  for f in $FOLDS; do
    if [[ "$r" == monai ]]; then
      out="$nnUNet_results/$DATASET_NAME/MONAI_ResUNetDS/fold_$f/validation"
      if [[ -n "$(ls "$out" 2>/dev/null)" ]]; then log "[skip] monai fold $f"; continue; fi
      log "monai fold $f"
      # shellcheck disable=SC2086
      sbatch --wait $SBATCH_ARGS --export=ALL,FOLD="$f" slurm/monai.sbatch >/dev/null
      [[ -n "$(ls "$out" 2>/dev/null)" ]] || log "  ERROR monai fold $f: see logs/monai-*.err"
      continue
    fi
    spec="${r%%@*}"; tr="${spec%%:*}"; pl="${spec#*:}"; bs=""; it=""
    if [[ "$r" == *@* ]]; then sfx="${r#*@}"; bs="${sfx%%:*}"; [[ "$sfx" == *:* ]] && it="${sfx#*:}"; fi
    out="$nnUNet_results/$DATASET_NAME/${tr}__${pl}__${CONFIG}/fold_$f"
    for ((i = 1; i <= MAX_RUNS; i++)); do
      if [[ -f "$out/checkpoint_final.pth" ]]; then
        [[ $i -eq 1 ]] && log "[skip] $tr $pl fold $f" || log "  $tr $pl fold $f completed"
        break
      fi
      log "$tr $pl fold $f: job $i/$MAX_RUNS"
      # shellcheck disable=SC2086
      sbatch --wait $SBATCH_ARGS \
        --export=ALL,FOLD="$f",TRAINER="$tr",PLANS="$pl",NNUNET_BATCH_SIZE="$bs",NNUNET_ITERS="${it:-$NNUNET_ITERS}" \
        slurm/train.sbatch >/dev/null
      if [[ ! -f "$out/checkpoint_latest.pth" && ! -f "$out/checkpoint_final.pth" ]]; then
        log "  ERROR: no checkpoint for $tr $pl fold $f (see logs/train-*.err). Moving on."
        break
      fi
    done
  done
done
log "queue finished"
