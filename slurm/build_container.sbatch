#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=build_nnunet
#SBATCH --output=logs/build-%j.out
#SBATCH --error=logs/build-%j.err
# Some clusters have a dedicated partition/QOS for container builds: add it here.

# Usage (from the repository folder):  sbatch slurm/build_container.sbatch
set -euo pipefail
source slurm/config.sh
if [[ -n "$SINGULARITY_MODULE" ]]; then module load "$SINGULARITY_MODULE"; fi
singularity build --fakeroot "$SIF" container/nnunet.def
singularity exec "$SIF" python -c "import nnunetv2, torch; print('nnunetv2 OK, torch', torch.__version__)"
