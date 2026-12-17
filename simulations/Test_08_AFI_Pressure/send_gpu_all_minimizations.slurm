#!/bin/bash
#SBATCH -J afi_all_tests
#SBATCH -o %x.o%j
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 48:0:0
#SBATCH --gres=gpu:1

set -e

echo "=========================================================="
echo "Starting AFI Full Minimization Benchmark Suite"
echo "Host: $(hostname)"
echo "Directory: $PWD"
echo "Allocated GPU: $SLURM_JOB_GPUS"
echo "Start time: $(date)"
echo "=========================================================="

module purge
module load cuda/12.4
module load miniforge
source activate mace_env

# 1/4: FIRE + RFO + FixSymmetry
if [ -f run_fire_rfo_sym.py ]; then
    echo ""
    echo ">>> [1/4] Running FIRE + RFO (FixSymmetry)..."
    python run_fire_rfo_sym.py
fi

# 2/4: FIRE + RFO + No Symmetry
if [ -f run_fire_rfo_no_sym.py ]; then
    echo ""
    echo ">>> [2/4] Running FIRE + RFO (No Symmetry)..."
    python run_fire_rfo_no_sym.py
fi

# 3/4: BFGS + RFO + FixSymmetry
if [ -f run_bfgs_rfo_sym.py ]; then
    echo ""
    echo ">>> [3/4] Running BFGS + RFO (FixSymmetry)..."
    python run_bfgs_rfo_sym.py
fi

# 4/4: BFGS + RFO + No Symmetry
if [ -f run_bfgs_rfo_no_sym.py ]; then
    echo ""
    echo ">>> [4/4] Running BFGS + RFO (No Symmetry)..."
    python run_bfgs_rfo_no_sym.py
fi

echo ""
echo "=========================================================="
echo "All 4 AFI minimizations completed successfully!"
echo "End time: $(date)"
echo "=========================================================="

echo "Job finished at $(date)" > JOB_FINISHED
echo "Job ID: ${SLURM_JOB_ID:-local}" >> JOB_FINISHED
