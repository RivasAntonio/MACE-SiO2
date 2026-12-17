#!/bin/bash
#SBATCH -J zeo5_mace_sio2
#SBATCH -o %x.o%j
#SBATCH -e %x.e%j
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 24:0:0
#SBATCH --gres=gpu:1

set -e

echo "=========================================================="
echo "Starting Test 11: ZEO-5 Minimization Benchmark -> MACE-SiO2"
echo "Host:          $(hostname)"
echo "Directory:     $PWD"
echo "Allocated GPU: $SLURM_JOB_GPUS"
echo "Start time:    $(date)"
echo "=========================================================="

module purge
module load cuda/12.4
module load miniforge
source activate mace_env

python optimization.py --device cuda

echo "Job finished at $(date)" > JOB_FINISHED
