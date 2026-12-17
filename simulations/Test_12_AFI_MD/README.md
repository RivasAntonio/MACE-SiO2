# Test 12: AFI Molecular Dynamics & Framework Flexibility Benchmark

This test suite evaluates molecular dynamics simulations and finite-temperature framework flexibility of the **AFI** zeolite framework containing 12-membered ring (12MR) linear channels.

---

## 1. Scientific Overview & Objectives

The AFI framework possesses one-dimensional 12MR cylindrical channels running parallel to the $c$-axis. Molecular dynamics simulations under finite temperature probe:
1. **Dynamic Framework Flexibility**: Tracking instantaneous $\mathrm{Si}-\mathrm{O}-\mathrm{Si}$ inter-tetrahedral hinge angles during thermal motion at $300\text{ K}$, especially probing the ideal $180^\circ$ linear bridging triplets.
2. **Channel Ellipticity & Distortion**: Probing whether thermal fluctuations induce transient distortions or symmetry breaking in the pore aperture.
3. **Multi-Model Comparison**: Comparing the fine-tuned potential (`MACE-SiO2`), Deep Potential (`DeepMD`), foundation potential (`MACE-m0`), and external baselines (`mace-matpes-r2scan`, classical `lammps`).

---

## 2. Directory Layout & Architecture

```
Calculations/Tests/Test_12_AFI_MD/
├── README.md                          # This documentation file
├── CONTCAR_AFI_MS_linear.vasp         # Pristine reference unit cell
├── optimization.py                    # Canonical pre-relaxation script (BFGS + FrechetCellFilter)
├── optimization.slurm                 # HPC batch job script for structural relaxation
├── md_npt.py                          # Canonical NPT equilibration and NVT production MD script
├── md.slurm                           # HPC batch job script for MD runs
├── analysis.ipynb                     # Single-model trajectory evaluation notebook
└── baselines/                         # External benchmark simulations
    ├── lammps/AFI/linear/             # Classical force field (SLC-FF) MD trajectory
    └── mace-matpes-r2scan/AFI/linear/ # Foundation MACE MatPES r²SCAN MD trajectory
```

Production simulations for each primary model are located in:
- [`Calculations/SiO2-FT/Test_12_AFI_MD/`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/SiO2-FT/Test_12_AFI_MD/) (`MACE-SiO2` fine-tuned)
- [`Calculations/DeepMD/Test_12_AFI_MD/`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/DeepMD/Test_12_AFI_MD/) (`DeepMD`)
- [`Calculations/MACE-m0/Test_12_AFI_MD/`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/MACE-m0/Test_12_AFI_MD/) (`MACE-m0`)

---

## 3. Simulation Protocols

In each model directory (`Calculations/<model>/Test_12_AFI_MD/`):
- **Optimization**: `optimization.py` relaxes the AFI structure using BFGS and `FrechetCellFilter` to $F_{\max} < 0.001\ \text{eV/\AA}$.
- **Equilibration**: `md_npt.py` runs an $NPT$ equilibration trajectory for $10\text{ ps}$ at $300\text{ K}$ and $0\text{ bar}$ using the Martyna-Tobias-Klein (MTK) barostat.
- **Production**: A $100\text{ ps}$ $NVT$ production trajectory at $300\text{ K}$ ($\Delta t = 1.0\text{ fs}$) records instantaneous coordinates to `outputs_md/prod_nvt300K.traj`.

---

## 4. Cross-Model Analysis

The comprehensive multi-model comparison analysis notebook is located at:
- [`Calculations/Analysis/notebooks/T12_AFI_MD_analysis.ipynb`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/Analysis/notebooks/T12_AFI_MD_analysis.ipynb)
- Pre-extracted angular data is cached at [`Calculations/Analysis/data/simulated/all_methods_angles.npz`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/Analysis/data/simulated/all_methods_angles.npz).
- Synchronized figures are saved to [`Calculations/Figures/`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/Figures/), [`Calculations/Analysis/images/`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Calculations/Analysis/images/), and root [`Figures/`](file:///home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/Figures/).
