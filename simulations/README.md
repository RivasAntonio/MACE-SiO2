# Atomistic Simulation & Benchmark Protocols

Clean Python simulation drivers, LAMMPS input scripts, and SLURM submission templates for every benchmark in the manuscript. All heavy `MACECalculator` and `DeepMD` runs are designed for GPU/CPU HPC execution (never run locally on workstations without GPUs).

| Folder | Manuscript Section | Protocol Summary |
| --- | --- | --- |
| `benchmark_941/` | Sec. 2.2, Fig. 2–3, 6 | `relax_compendium.py`: 941-state variable-cell `FIRE+RFO` relaxations across 199 topologies at $-0.40, -0.20, 0.00, +1.00, +1.50\ \text{GPa}$ |
| `rho_pwn_transitions/` | Sec. 2.4, Fig. 5 | Sequential `BFGS+RFO` compression/decompression + $Im\bar{3}m$ symmetry-fixed branches (`rho_pwn_branches.py`, `rings8.py`, `optimization_*.py`) for **RHO** and **PWN** |
| `Test_01_Thermal_Expansion/` | ESI Sec. S4, Figs. S6–S8 | Anisotropic & isotropic MTK $NPT$ MD sweeps for **CHA**, **LTA**, and **FAU** |
| `Test_03_Phonons/` | ESI Sec. S2, Figs. S3–S4 | Phonopy finite-displacement force constants and vibrational DOS for **LTA** |
| `Test_04_Bulk_Modulus/` | ESI Sec. S3, Fig. S5 | Room-temperature $P\text{--}V$ bulk modulus fitting for **FAU** and **MFI** |
| `Test_06_Extra_Large_Pore/` | ESI Sec. S1, Figs. S1–S2 | `D4R` / `T4R` secondary building unit thermal stability at 10, 300, and 800 K in **AST**, **BEC**, and **LTA** |
| `Test_07_NVE_Stability/` | Methods, Sec. 4.4 | 10 ns microcanonical $NVE$ energy drift & throughput benchmark on 576-atom **FAU** |
| `Test_08_AFI_Pressure/` | Sec. 2.3, Fig. 4, Fig. S16 | High-pressure compression/decompression ($0 \leftrightarrow 5\ \text{GPa}$) for **AFI** (`FIRE+RFO` unconstrained & $P6/mcc$ `BFGS+RFO`) |
| `Test_09_ITE_Pressure/` | ESI Sec. S5 | Anisotropic MTK $NPT$ simulation of **ITE** at $-0.40$ and $+1.00\ \text{GPa}$ |
| `Test_10_JU87_3MR_Pressure/` | Sec. 2.5, Fig. 6, Table 2 | Hydrostatic pressure sweep ($-0.40$ to $+1.50\ \text{GPa}$) on $1\times 1\times 2$ **JU-87** (18MR/3MR) |
| `Test_11_ZEO5_Minimization/` | ESI Sec. S9 | 0 GPa structural relaxation of 288-atom **HZF** (ZEO-5) |
| `Test_12_AFI_MD/` | Sec. 2.3, Fig. 4c | 300 K $NPT$/$NVT$ MD for **AFI** across MLFFs plus LAMMPS (`SLC-FF`) and `MACE-MatPES-r2SCAN-0` baselines |
