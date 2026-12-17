#!/bin/bash
#SBATCH -J phonons_mace_sio2
#SBATCH -o %x.o%j
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 48:0:0
#SBATCH --gres=gpu:1

set -euo pipefail

ulimit -s unlimited
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "Allocated GPU: ${SLURM_JOB_GPUS:-none}"

ORIGINAL_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
export PHONONS_MODEL_DIR="$(cd "$ORIGINAL_DIR/../.." && pwd)/models"
JOB_ID="${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
SCRATCH_DIR="/gpfs/scratch/qp252984/${JOB_ID}_mace_sio2_LTA"

sync_back() {
    local rc=$?
    set +e
    cd "$SCRATCH_DIR" 2>/dev/null || return $rc
    if ls -d outputs_* >/dev/null 2>&1; then
        echo "Archiving outputs_* to outputs.tar.bz2..."
        tar -cjf outputs.tar.bz2 outputs_*
        cp -f outputs.tar.bz2 "$ORIGINAL_DIR/"
        rsync -a outputs_* "$ORIGINAL_DIR/"
    fi
    if [ "$rc" -eq 0 ]; then
        {
            echo "Job finished at $(date)"
            echo "Job ID: ${SLURM_JOB_ID:-local}"
            echo "Scratch directory: $SCRATCH_DIR"
        } > "$ORIGINAL_DIR/JOB_FINISHED"
    else
        echo "Job exited with code $rc at $(date)" > "$ORIGINAL_DIR/JOB_FAILED"
    fi
    return $rc
}
trap sync_back EXIT TERM INT

echo "Creating scratch directory: $SCRATCH_DIR"
mkdir -p "$SCRATCH_DIR"
rsync -a --exclude='*.o*' "$ORIGINAL_DIR/" "$SCRATCH_DIR/"
cd "$SCRATCH_DIR"

module purge
module load cuda/12.4
module load miniforge
source activate mace_env

python force_constants.py
python compute_dos.py
