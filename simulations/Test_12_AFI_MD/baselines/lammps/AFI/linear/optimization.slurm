#!/bin/bash
#SBATCH --job-name=LAMMPS-AFI-linear-opt
#SBATCH -o optimization.out
#SBATCH -e optimization.err
#SBATCH -p week
#SBATCH --ntasks=8
#SBATCH -N 1
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=1

ulimit -s unlimited
ulimit -t unlimited

# ==== LOAD MODULES ====
module purge
module load gnu13/13.2.0 openmpi5 openblas fftw scalapack hdf5 gsl

echo "=== Job started ==="
echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Job name: AFI linear optimization"

# Run LAMMPS optimization
mpirun -np 8 ~/software/lammps-classic/bin/lmp -in optimization.in

echo "Optimization completed"
echo "Date: $(date)"
