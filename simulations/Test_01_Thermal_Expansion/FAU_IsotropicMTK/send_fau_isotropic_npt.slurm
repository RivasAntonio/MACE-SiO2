#!/bin/bash
#SBATCH -J fau_npt_mace_sio2
#SBATCH -o slurm_%x_%j.out
#SBATCH -e slurm_%x_%j.err
#SBATCH -p andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 2-00:00:00
#SBATCH --gres=gpu:1

set -e

echo "=== FAU IsotropicMTKNPT Simulation (MACE-SiO2) ==="
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "GPU:  $CUDA_VISIBLE_DEVICES"

module purge || true
module load cuda/12.4 || true
module load miniforge || true

# Activate conda/mamba environment
source activate mace_env || conda activate mace_env || micromamba activate mace_env

python run_fau_isotropic_npt.py --device cuda
echo "Simulation completed at $(date)"
