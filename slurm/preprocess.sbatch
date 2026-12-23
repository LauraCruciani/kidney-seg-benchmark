#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=nnunet_prep
#SBATCH --output=logs/prep-%j.out
#SBATCH --error=logs/prep-%j.err

# Fingerprint, plans (default U-Net, ResEnc M, ResEnc L) and preprocessing. CPU only.
# Prerequisite: dataset converted to $nnUNet_raw/$DATASET_NAME (scripts/convert_kipa.py).
# All three plans share the same preprocessed data (nnUNetPlans_3d_fullres).
set -euo pipefail
source slurm/config.sh
run_in_container nnUNetv2_extract_fingerprint -d "$DATASET_ID" --verify_dataset_integrity -np 8
for PL in ExperimentPlanner nnUNetPlannerResEncM nnUNetPlannerResEncL; do
    run_in_container nnUNetv2_plan_experiment -d "$DATASET_ID" -pl "$PL"
done
run_in_container nnUNetv2_preprocess -d "$DATASET_ID" -plans_name nnUNetPlans -c "$CONFIG" -np 8
