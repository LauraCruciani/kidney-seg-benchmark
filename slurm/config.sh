#!/bin/bash
# Settings shared by all SLURM scripts. Adapt the paths HERE.

# Repository folder on the cluster (jobs are submitted from here)
export PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"

# Data and results (a few tens of GB for the full benchmark): preferably a fast shared/project filesystem
export DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data}"
export nnUNet_raw="$DATA_DIR/nnUNet_raw"
export nnUNet_preprocessed="$DATA_DIR/nnUNet_preprocessed"

# Singularity/Apptainer image and, if your cluster uses environment modules, the module that provides it
export SIF="${SIF:-$PROJECT_DIR/container/nnunet.sif}"
export SINGULARITY_MODULE="${SINGULARITY_MODULE:-}"    # e.g. "singularity" or "apptainer"; empty = already in PATH

# nnU-Net dataset and default configuration
export DATASET_ID="${DATASET_ID:-501}"
export DATASET_NAME="Dataset${DATASET_ID}_KiPA"
export CONFIG="${CONFIG:-3d_fullres}"
export PLANS="${PLANS:-nnUNetResEncUNetMPlans}"
export TRAINER="${TRAINER:-nnUNetTrainerBench}"

# Benchmark trainers (trainers/benchmark_trainers.py) and training length
export nnUNet_extTrainer="$PROJECT_DIR/trainers"
export NNUNET_EPOCHS="${NNUNET_EPOCHS:-250}"          # 250 = benchmark protocol; 1000 = full nnU-Net recipe
export NNUNET_ITERS="${NNUNET_ITERS:-250}"            # iterations per epoch
export NNUNET_BATCH_SIZE="${NNUNET_BATCH_SIZE:-}"     # empty = batch size from the plans
export nnUNet_results="$DATA_DIR/nnUNet_results_${NNUNET_EPOCHS}ep"
export nnUNet_compile="${nnUNet_compile:-f}"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-6}"      # data-augmentation workers (<= CPUs per job)

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" "$PROJECT_DIR/logs"

# Run a command inside the container with GPU support
run_in_container() {
    if [[ -n "$SINGULARITY_MODULE" ]]; then set +u; module load "$SINGULARITY_MODULE"; set -u; fi
    singularity exec --nv --bind "$PROJECT_DIR" --bind "$DATA_DIR" \
        --env nnUNet_raw="$nnUNet_raw",nnUNet_preprocessed="$nnUNet_preprocessed",nnUNet_results="$nnUNet_results",nnUNet_n_proc_DA="$nnUNet_n_proc_DA",nnUNet_extTrainer="$nnUNet_extTrainer",NNUNET_EPOCHS="$NNUNET_EPOCHS",NNUNET_ITERS="$NNUNET_ITERS",NNUNET_BATCH_SIZE="$NNUNET_BATCH_SIZE",nnUNet_compile="$nnUNet_compile",PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$SIF" "$@"
}
