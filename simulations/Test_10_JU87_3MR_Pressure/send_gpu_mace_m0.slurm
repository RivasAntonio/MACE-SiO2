#!/bin/bash
#SBATCH -J ju87_mace_m0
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
echo "Starting Test 10: JU-87 (3MR) Benchmark -> MACE-m0"
echo "Host:          $(hostname)"
echo "Directory:     $PWD"
echo "Allocated GPU: $SLURM_JOB_GPUS"
echo "Start time:    $(date)"
echo "=========================================================="

module purge
module load cuda/12.4
module load miniforge
source activate mace_env

python run_ju87_minimization.py --model MACE-m0 --device cuda

echo "Job finished at $(date)" > JOB_FINISHED_MACE_M0
