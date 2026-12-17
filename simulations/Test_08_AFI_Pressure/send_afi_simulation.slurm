#!/bin/bash
#SBATCH --job-name=AFI_SIM_SUITE
#SBATCH -o %x_%j.out
#SBATCH -e %x_%j.err
#SBATCH -p gpu_v100_week2
#SBATCH --qos=pweek2
#SBATCH --gres=gpu:1
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH --time=14-00:00:00
#SBATCH -w nodo45

# ==============================================================================
# AFI Multi-Pressure Simulation Suite: Unit Cell vs. 112 Supercell
# Protocol: {BFGS, FIRE} + RFO with fmax 1e-3 and 1e-4
# System: Unit cell (AFI_IZA.cif, 72 atoms) & 112 supercell (AFI_112.cif, 144 atoms)
# ==============================================================================

ulimit -s unlimited
ulimit -t unlimited

# Environment setup
module purge
module load cuda/12.8.12 2>/dev/null || module load cuda/12.4 2>/dev/null || true

# Conda activation with fallback
if [ -f ~/software/miniforge3/etc/profile.d/conda.sh ]; then
    source ~/software/miniforge3/etc/profile.d/conda.sh
elif [ -f ~/.bashrc ]; then
    source ~/.bashrc
fi

if conda info --envs 2>/dev/null | grep -q "mace-source"; then
    conda activate mace-source
elif conda info --envs 2>/dev/null | grep -q "mace_env"; then
    conda activate mace_env
else
    source activate mace_env 2>/dev/null || true
fi

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

echo "========================================================================"
echo "Starting AFI Simulation Suite on $(hostname)"
echo "Directory:  $(pwd)"
echo "Date/Time:  $(date)"
echo "CUDA Device: ${CUDA_VISIBLE_DEVICES:-0}"
echo "========================================================================"

# Run full matrix: unit_cell + 112_supercell with {BFGS, FIRE} + RFO (fmax 1e-3 -> 1e-4)
python run_afi_simulation.py \
    --cell-type all \
    --optimizer all \
    --symmetry no_sym \
    --fmax-stage1 1e-3 \
    --fmax-rfo 1e-4 \
    --maxsteps-stage1 10000 \
    --maxsteps-rfo 10000 \
    --maxstep 0.04 \
    --pressures "0.0,0.6,1.2,1.8,2.5,3.2,4.0,5.0"

echo ""
echo "========================================================================"
echo "AFI Simulation Suite Completed at $(date)"
echo "========================================================================"
exit 0
