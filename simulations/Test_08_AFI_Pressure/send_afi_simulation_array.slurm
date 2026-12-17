#!/bin/bash
#SBATCH --job-name=AFI_ARRAY
#SBATCH -o %x_%A_%a.out
#SBATCH -e %x_%A_%a.err
#SBATCH -p gpu_v100_week2
#SBATCH --qos=pweek2
#SBATCH --gres=gpu:1
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH --time=14-00:00:00
#SBATCH -w nodo45
#SBATCH --array=1-4%4

# ==============================================================================
# AFI Parallel Multi-GPU Job Array: Unit Cell vs. 112 Supercell
# Task 1: Unit Cell + BFGS+RFO
# Task 2: Unit Cell + FIRE+RFO
# Task 3: 112 Supercell + BFGS+RFO
# Task 4: 112 Supercell + FIRE+RFO
# ==============================================================================

ulimit -s unlimited
ulimit -t unlimited

# Environment setup
module purge
module load cuda/12.8.12 2>/dev/null || module load cuda/12.4 2>/dev/null || true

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

# Select configuration by task ID
case ${SLURM_ARRAY_TASK_ID} in
    1)
        CELL="unit_cell"
        OPT="bfgs"
        ;;
    2)
        CELL="unit_cell"
        OPT="fire"
        ;;
    3)
        CELL="112_supercell"
        OPT="bfgs"
        ;;
    4)
        CELL="112_supercell"
        OPT="fire"
        ;;
    *)
        echo "Error: Unknown SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
        exit 1
        ;;
esac

echo "========================================================================"
echo "AFI Task ${SLURM_ARRAY_TASK_ID}: System=${CELL} | Optimizer=${OPT}+RFO"
echo "Host:        $(hostname)"
echo "Directory:   $(pwd)"
echo "CUDA Device: ${CUDA_VISIBLE_DEVICES:-0}"
echo "Start time:  $(date)"
echo "========================================================================"

python run_afi_simulation.py \
    --cell-type ${CELL} \
    --optimizer ${OPT} \
    --symmetry no_sym \
    --fmax-stage1 1e-3 \
    --fmax-rfo 1e-4 \
    --maxsteps-stage1 10000 \
    --maxsteps-rfo 10000 \
    --maxstep 0.04 \
    --pressures "0.0,0.6,1.2,1.8,2.5,3.2,4.0,5.0"

echo "Task ${SLURM_ARRAY_TASK_ID} finished successfully at $(date)"
exit 0
