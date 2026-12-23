# Environment for running the benchmark on a workstation. Usage: source env.sh
# Adapt DATA_DIR (needs ~2 GB for data + a few tens of GB for results) and the Python environment line.
export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data}"
export nnUNet_raw="$DATA_DIR/nnUNet_raw"
export nnUNet_preprocessed="$DATA_DIR/nnUNet_preprocessed"
export NNUNET_EPOCHS="${NNUNET_EPOCHS:-250}"
export nnUNet_results="$DATA_DIR/nnUNet_results_${NNUNET_EPOCHS}ep"
export nnUNet_extTrainer="$PROJECT_DIR/trainers"   # makes the benchmark trainers visible to nnUNetv2_train
export nnUNet_compile="${nnUNet_compile:-f}"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"
export DATASET_ID=501
export DATASET_NAME="Dataset${DATASET_ID}_KiPA"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

# Activate your Python environment here, e.g.:
# source ~/venvs/kidney-seg/bin/activate
