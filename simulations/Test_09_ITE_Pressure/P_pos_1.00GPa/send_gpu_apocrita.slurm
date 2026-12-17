#!/bin/bash
#SBATCH -J ITE-+1.00G-Tests
#SBATCH -o slurm.out
#SBATCH -e slurm.err
#SBATCH -p andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8                 # 8 cores
#SBATCH --cpus-per-gpu=8     # 8 cores per GPU
#SBATCH -t 24:00:00          # 24 hours runtime
#SBATCH --gres=gpu:1         # 1 GPU

set -e

echo "Allocated GPU: "

module purge
# CUDA omitted for DeepMD
module load miniforge
source activate mace_env

python npt_simulation.py
