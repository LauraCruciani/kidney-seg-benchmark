#!/bin/bash
# End-to-end test of every trainer: 2 tiny epochs + final validation on fold 0.
# Checks that the code runs; the results are NOT meaningful. Output in $DATA_DIR/smoke_results.
#
# Usage:  bash scripts/smoke_test.sh [TRAINER:PLANS[@batch] ...]
cd "$(dirname "$0")/.."
source env.sh
export nnUNet_results="$DATA_DIR/smoke_results"
export NNUNET_EPOCHS=2 NNUNET_ITERS=5 NNUNET_VAL_ITERS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$nnUNet_results" logs/smoke

RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=(
  nnUNetTrainerBench:nnUNetPlans
  nnUNetTrainerBench:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_ResUNetDS:nnUNetPlans
  nnUNetTrainerBench_SkelRecall:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_clDice:nnUNetResEncUNetMPlans
  nnUNetTrainerBench_SwinUNETR:nnUNetPlans@1
  nnUNetTrainerBench_MedNeXtB:nnUNetPlans@1
)

for r in "${RUNS[@]}"; do
  tp="${r%@*}"; bs=""; [[ "$r" == *@* ]] && bs="${r#*@}"
  tr="${tp%%:*}"; pl="${tp#*:}"
  log="logs/smoke/${tr}__${pl}.log"
  echo "=== $tr ($pl) ${bs:+batch=$bs}"
  start=$(date +%s)
  NNUNET_BATCH_SIZE="$bs" nnUNetv2_train $DATASET_ID 3d_fullres 0 -tr "$tr" -p "$pl" > "$log" 2>&1
  rc=$?
  val="$nnUNet_results/$DATASET_NAME/${tr}__${pl}__3d_fullres/fold_0/validation"
  n=$(ls "$val"/*.nii.gz 2>/dev/null | wc -l)
  echo "    exit=$rc  predictions=$n  time=$(( $(date +%s) - start ))s  log=$log"
  [ $rc -ne 0 ] && tail -5 "$log"
done
