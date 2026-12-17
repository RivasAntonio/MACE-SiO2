#!/bin/bash
#SBATCH -J MACE-Interface-Energy
#SBATCH -o slurm.out
#SBATCH -e slurm.err
#SBATCH -p andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8                 # 8 cores
#SBATCH --cpus-per-gpu=8     # 8 cores per GPU
#SBATCH -t 10-00:00:00         # 10 days runtime
#SBATCH --gres=gpu:1         # 1 GPU

set -e

echo "Allocated GPU: $SLURM_JOB_GPUS"

module purge
module load cuda/12.4
module load miniforge
source activate mace_env

python optimization.py
python nve_simulation.py
