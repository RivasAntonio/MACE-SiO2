#!/bin/bash
#SBATCH --job-name=LAMMPS-AFI-linear-md
#SBATCH -o out.out
#SBATCH -e err.err
#SBATCH -p week
#SBATCH --ntasks=8
#SBATCH -N 1
#SBATCH --time=5-00:00:00
#SBATCH --cpus-per-task=1

ulimit -s unlimited
ulimit -t unlimited

# ==== LOAD MODULES ====
module purge
module load gnu13/13.2.0 openmpi5 openblas fftw scalapack hdf5 gsl

echo "=== Job started ==="
echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Job name: AFI linear MD (NPT+NVT)"i

export LD_LIBRARY_PATH=/home/arivbla1/software/lammps-classic/lib64:$LD_LIBRARY_PATH

# Run LAMMPS MD simulation
mpirun -np 8 ~/software/lammps-classic/bin/lmp -in md_npt.in -log outputs_md/log.lammps

echo "MD simulation completed"
echo "Date: $(date)"
