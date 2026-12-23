#!/bin/bash
# Runs the 5-fold benchmark trainings one after the other on a single workstation GPU.
# Every run resumes from the last checkpoint (--c) and completed folds are skipped: it can be stopped (Ctrl-C)
# and restarted at any time.
#
# Usage:
#   bash scripts/run_benchmark.sh                                       # default queue (fits in a 12 GB GPU)
#   bash scripts/run_benchmark.sh nnUNetTrainerBench:nnUNetResEncUNetMPlans
#   FOLDS="0 1" bash scripts/run_benchmark.sh ...                       # only some folds
#   bash scripts/run_benchmark.sh monai                                 # ResUNet-DS with the plain MONAI pipeline
#   bash scripts/run_benchmark.sh nnUNetTrainerBench_MedNeXtB:nnUNetPlans@1:500
#        suffix @batch:iterations -> for models that do not fit at batch 2; with batch 1 and 500 iterations per
#        epoch the model sees the same number of patches as the others (2 x 250)
# Run it inside screen/tmux, or detached:
#   setsid nohup bash scripts/run_benchmark.sh > logs/bench/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FOLDS="${FOLDS:-0 1 2 3 4}"
mkdir -p logs/bench

RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=(
  nnUNetTrainerBench:nnUNetPlans                 # nnU-Net (Isensee et al. 2021)
  nnUNetTrainerBench:nnUNetResEncUNetMPlans      # nnU-Net ResEnc M (Isensee et al. 2024)
  nnUNetTrainerBench_SkelRecall:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_clDice:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_ResUNetDS:nnUNetPlans
  monai
  nnUNetTrainerBench_SwinUNETR:nnUNetPlans@1:500   # does not fit in 12 GB at batch 2
  nnUNetTrainerBench_MedNeXtB:nnUNetPlans@1:500    # does not fit in 12 GB at batch 2
)

for r in "${RUNS[@]}"; do
  for f in $FOLDS; do
    if [ "$r" = "monai" ]; then
      out="$nnUNet_results/$DATASET_NAME/MONAI_ResUNetDS/fold_$f"
      if [ -n "$(ls "$out/validation" 2>/dev/null)" ]; then echo "[skip] monai fold $f"; continue; fi
      echo "[$(date '+%F %T')] monai fold $f"
      python scripts/monai_baseline.py --fold "$f" > "logs/bench/monai_fold$f.log" 2>&1 \
        || { echo "  ERROR, see logs/bench/monai_fold$f.log"; tail -3 "logs/bench/monai_fold$f.log"; }
      continue
    fi
    spec="${r%%@*}"; tr="${spec%%:*}"; pl="${spec#*:}"
    bs=""; it=""
    if [[ "$r" == *@* ]]; then sfx="${r#*@}"; bs="${sfx%%:*}"; [[ "$sfx" == *:* ]] && it="${sfx#*:}"; fi
    out="$nnUNet_results/$DATASET_NAME/${tr}__${pl}__3d_fullres/fold_$f"
    if [ -f "$out/checkpoint_final.pth" ] && [ -n "$(ls "$out/validation" 2>/dev/null)" ]; then
      echo "[skip] $tr $pl fold $f"; continue
    fi
    echo "[$(date '+%F %T')] $tr $pl fold $f ($NNUNET_EPOCHS epochs${bs:+, batch $bs}${it:+, $it it/epoch})"
    NNUNET_BATCH_SIZE="$bs" NNUNET_ITERS="${it:-${NNUNET_ITERS:-250}}" \
      nnUNetv2_train "$DATASET_ID" 3d_fullres "$f" -tr "$tr" -p "$pl" --c > "logs/bench/${tr}__${pl}__fold$f.log" 2>&1 \
      || { echo "  ERROR, see logs/bench/${tr}__${pl}__fold$f.log"; tail -3 "logs/bench/${tr}__${pl}__fold$f.log"; }
  done
done
echo "[$(date '+%F %T')] queue finished. Report: python scripts/benchmark_report.py"
