# Test 11: ZEO-5 Minimization — MACE-SiO2

This folder is configured to run the hydrostatic pressure minimization ($P = 0.0$ GPa) of the **ZEO-5** extra-large-pore pure-silica zeolite (288 atoms: 96 Si, 192 O) using the fine-tuned **MACE-SiO2** potential (`zeolite.model`).

## Files
- `ZEO-5.cif` & `ZEO-5_POSCAR.vasp`: Initial structure files matching DFT reference.
- `optimization.py`: 2-stage minimization script (BFGS $10^{-3}\text{ eV/\AA} \to$ RFO $10^{-4}\text{ eV/\AA}$) with `FrechetCellFilter`.
- `send_gpu_apocrita.slurm`: SLURM batch submission script for Queen Mary Apocrita GPU cluster.

## Execution on Cluster
```bash
sbatch send_gpu_apocrita.slurm
```
Output files will be saved in `outputs_optimization/posit_00.00GPa/` and summarized in `outputs_optimization/summary_MACE-SiO2.tsv`.
