#!/bin/bash
#SBATCH --job-name=fau_npt_ft
#SBATCH -o %x.out
#SBATCH -e %x.err
#SBATCH -p gpu_v100_week2
#SBATCH --qos=pweek2
#SBATCH --gres=gpu:1
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH --time=14-00:00:00
#SBATCH -w nodo45

ulimit -s unlimited
ulimit -t unlimited

module purge
module load cuda/12.8.12

source ~/software/miniforge3/etc/profile.d/conda.sh
conda activate mace-source

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8


export PYTORCH_ALLOC_CONF=expandable_segments:True
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

python run_fau_isotropic_npt.py --model /mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model
exit 0
