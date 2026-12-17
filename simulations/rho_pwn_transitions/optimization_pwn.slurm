#!/bin/bash
#SBATCH --job-name=PWN_MACE_SiO2
#SBATCH -o slurm.out
#SBATCH -e slurm.err
#SBATCH -p gpu_v100_week2
#SBATCH --qos=pweek2
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --cpus-per-task=8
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

# ==========================================================
# Directories
# ==========================================================
ORIGDIR="${SLURM_SUBMIT_DIR}"
SCRATCHDIR="/mnt/beegfs/scratch/arivbla1/pwn/${SLURM_JOB_ID}"

mkdir -p "${SCRATCHDIR}"

echo "Directorio original: ${ORIGDIR}"
echo "Directorio scratch : ${SCRATCHDIR}"

# ==========================================================
# Initial copy to scratch
# ==========================================================
echo "Copiando archivos necesarios al scratch..."

rsync -a \
    --exclude 'slurm.out' \
    --exclude 'slurm.err' \
    "${ORIGDIR}/" \
    "${SCRATCHDIR}/"

# ==========================================================
# Recovery cleanup function
# ==========================================================
cleanup() {
    echo "Copiando resultados finales..."

    rsync -a \
        --exclude 'send_c3upo_gpu.slurm' \
        --exclude 'optimization.slurm' \
        --exclude 'optimization.py' \
        --exclude 'slurm.out' \
        --exclude 'slurm.err' \
        "${SCRATCHDIR}/" \
        "${ORIGDIR}/"

    echo "Eliminando scratch..."
    rm -rf "${SCRATCHDIR}"

    echo "Fin del cleanup"
}

trap cleanup EXIT

# ==========================================================
# Execution
# ==========================================================
cd "${SCRATCHDIR}" || exit 1

echo "Inicio: $(date)"
echo "Ejecutando en $(hostname)"

MODEL_PATH="/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model"
python optimization.py --direction both --fmax-fire 0.005 --fmax-rfo 0.001 --maxstep 0.04 --model-path "${MODEL_PATH}" > optimization.log 2>&1

echo "Fin: $(date)"
exit 0
