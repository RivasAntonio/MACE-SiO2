#!/bin/bash
#SBATCH -J ju87_all_models
#SBATCH -o %x.o%j
#SBATCH -e %x.e%j
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 48:0:0
#SBATCH --gres=gpu:1

set -e

echo "=========================================================="
echo "Starting Test 10: JU-87 (3MR) Pressure Benchmark (All 3 Models)"
echo "Host:          $(hostname)"
echo "Directory:     $PWD"
echo "Allocated GPU: $SLURM_JOB_GPUS"
echo "Start time:    $(date)"
echo "=========================================================="

module purge
module load cuda/12.4
module load miniforge

# -----------------------------------------------------------------------------
# 1/3: MACE-SiO2
# -----------------------------------------------------------------------------
echo ""
echo ">>> [1/3] Running MACE-SiO2 (5 pressures: -0.40 to +1.50 GPa)..."
source activate mace_env
python run_ju87_minimization.py --model MACE-SiO2 --device cuda

# -----------------------------------------------------------------------------
# 2/3: MACE-m0
# -----------------------------------------------------------------------------
echo ""
echo ">>> [2/3] Running MACE-m0 (5 pressures: -0.40 to +1.50 GPa)..."
source activate mace_env
python run_ju87_minimization.py --model MACE-m0 --device cuda

# -----------------------------------------------------------------------------
# 3/3: DeepMD
# -----------------------------------------------------------------------------
echo ""
echo ">>> [3/3] Running DeepMD (5 pressures: -0.40 to +1.50 GPa)..."
source activate deepmd_env 2>/dev/null || source activate mace_env
python run_ju87_minimization.py --model DeepMD --device cuda

# -----------------------------------------------------------------------------
# Post-Processing & Comparative Evaluation
# -----------------------------------------------------------------------------
echo ""
echo ">>> Running comparison against DFT reference..."
source activate mace_env
python compare_ju87_models_vs_dft.py

echo ""
echo "=========================================================="
echo "All JU-87 benchmark minimizations completed successfully!"
echo "End time: $(date)"
echo "=========================================================="

echo "Job finished at $(date)" > JOB_FINISHED_ALL
echo "Job ID: ${SLURM_JOB_ID:-local}" >> JOB_FINISHED_ALL
