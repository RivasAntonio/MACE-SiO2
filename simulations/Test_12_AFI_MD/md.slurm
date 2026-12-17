#!/bin/bash
#SBATCH --job-name=MLFF-zeolite-MD
#SBATCH -o MLFF-zeolite-MD.out
#SBATCH -e MLFF-zeolite-MD.err
#SBATCH -p gpu_v100_week
#SBATCH --qos=pday
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --time=6-12:00:00           
#SBATCH --cpus-per-task=12          
#SBATCH -w nodo45

ulimit -s unlimited
ulimit -t unlimited

# ==== CARGA DE MÓDULOS ====
module purge
module load cuda/12.8.12

# ==== MONITOREO ====
bash ~/bin/jobs_running.sh

# ==== CONFIGURACIÓN DE ENTORNO ====
source ~/software/miniforge3/etc/profile.d/conda.sh
conda activate mace-source

echo "=== Script iniciado ==="
echo "Fecha: $(date)"

python md_npt.py

echo "Training completed"
echo "Fecha: $(date)"

