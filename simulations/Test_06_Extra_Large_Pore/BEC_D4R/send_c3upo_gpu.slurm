#!/bin/bash
#SBATCH -J test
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

# Run optimization if present
if [ -f optimization.py ]; then
    echo "Running optimization..."
    python optimization.py
fi

# Run other python scripts (stability.py)
for script in *.py; do
    if [ -f "$script" ] && [ "$script" != "optimization.py" ]; then
        echo "Running $script..."
        python "$script"
    fi
done

# Compress output directories if they exist
if ls -d outputs_* >/dev/null 2>&1; then
    echo "Compressing results to bz2..."
    tar -cjf outputs.tar.bz2 outputs_*
fi

echo "Job finished at $(date)" > JOB_FINISHED
