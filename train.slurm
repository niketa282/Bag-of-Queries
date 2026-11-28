#!/bin/bash
#SBATCH --job-name=boq
#SBATCH --partition=a100,swarm_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/%x_%j.out

# Usage (from the BoQ folder):
#   sbatch train.slurm                # no augmentation baseline
#   sbatch train.slurm rotate         # rotate | shear_x | shear_y | translate_x | translate_y
#   sbatch train.slurm rotate 2025    # optional second argument: seed (default 190223)

GEO_AUG=${1:-none}
SEED=${2:-190223}

source /iridisfs/ixsoftware/conda/miniconda-py3/etc/profile.d/conda.sh
conda activate boq
cd /iridisfs/home/ng3n18/projects/BoQ

nvidia-smi
echo "geo_aug=${GEO_AUG} seed=${SEED}"

# train.py has no "none" choice: omit --geo_aug for the baseline
AUG_ARG=""
if [ "${GEO_AUG}" != "none" ]; then
    AUG_ARG="--geo_aug ${GEO_AUG}"
fi

python train.py ${AUG_ARG} --seed ${SEED} --nw ${SLURM_CPUS_PER_TASK:-8}
