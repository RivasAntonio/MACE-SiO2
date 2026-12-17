#!/bin/bash
#SBATCH -J fau_npt_mace_sio2_arr
#SBATCH -o slurm_%x_%A_%a.out
#SBATCH -e slurm_%x_%A_%a.err
#SBATCH -p andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 1-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-4

set -e

TEMPS=(105.0 200.0 300.0 400.0 475.0)
TARGET_TEMP=${TEMPS[$SLURM_ARRAY_TASK_ID]}

echo "=== FAU IsotropicMTKNPT Simulation (MACE-SiO2) - T = ${TARGET_TEMP} K ==="
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "Allocated GPU: ${SLURM_JOB_GPUS:-$CUDA_VISIBLE_DEVICES}"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID (Target T = ${TARGET_TEMP} K)"

module purge || true
module load cuda/12.4 || true
module load miniforge || true

# Activate conda/mamba environment
source activate mace_env || conda activate mace_env || micromamba activate mace_env

python run_fau_isotropic_npt.py --device cuda --temperatures ${TARGET_TEMP}
echo "Simulation for T = ${TARGET_TEMP} K completed at $(date)"
