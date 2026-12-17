# Machine-Learned Modelling of Phase Transitions and Anomalous Compressibility in Large-Pore Silica Zeolites

Companion code, structures, trained potentials, simulation protocols, processed datasets, and plotting scripts for the manuscript:

> **Machine-learned modelling of phase transitions and anomalous compressibility in large-pore silica zeolites**  
> Antonio Rivas-Blanco, Fátima Ruíz-Ceballos, A. Rabdel Ruíz-Salvador, Said Hamad, and Salvador R. G. Balestra  
> *Universidad Pablo de Olavide & Universidad de Sevilla*

- **GitHub Repository** (`https://github.com/RivasAntonio/MACE-SiO2`, `< 100 MB` per file): simulation scripts, multi-head fine-tuning protocol, processing/plotting pipelines, canonical input structures, compact domain potentials (`MACE-SiO2`, `DeePMD`), and pre-processed tabular datasets + manuscript figures.
- **Zenodo Archive** (`https://doi.org/10.5281/zenodo.25330389`): all files `> 100 MB`, foundation models (`MACE-MP-0`, `MACE-MatPES-r2SCAN-0`), the 26,507-frame r$^2$SCAN+rVV10 training/validation/test `.xyz` splits, all raw MLFF trajectories (`.traj`, `.lammpstrj`) and thermodynamic logs (`.log`), raw VASP DFT outputs (`POTCAR` excluded), and fine-tuning logs/checkpoints.

---

## 1. Scientific Highlights

- **Compact Pressure-Sampled Training Set**: **26,507** $\mathrm{r}^2$SCAN+rVV10 configurations across **31** $\mathrm{SiO_2}$ structures (27 zeolites + 4 dense polymorphs) sampled at $-0.40, -0.20, 0.00, +1.00, +1.50\ \text{GPa}$ (relaxations, 300–1500 K NVT ramps, and 450/1000 K NPT MD) — 11× smaller than Si-ZEO22 (`DeePMD`).
- **941-State Multi-Pressure Benchmark (199 Frameworks)**: `MACE-SiO2` achieves **$\mathrm{MAE}(\Delta E_{\mathrm{quartz}}) = 1.01\ \text{meV/atom}$** ($\mathrm{MAE}(\Delta H) = 1.31\ \text{meV/atom}$) and **$1.56\%$** cell volume MAE against $\mathrm{r}^2$SCAN+rVV10, compared with $9.18\ \text{meV/atom}$ / $2.81\%$ (`DeePMD`), $45.82\ \text{meV/atom}$ / $6.28\%$ (`MACE-MP-0`, which places 98/197 zeolites below $\alpha$-quartz at 0 GPa), and $39.25\ \text{meV/atom}$ / $3.70\%$ (`MACE-MatPES-r2SCAN-0`).
- **Zero-Shot Transfer to Unseen Topologies**: Equal accuracy on the **173** frameworks absent from training ($1.01\ \text{meV/atom}$), including **56** large- and extra-large-pore ($\ge 12\text{MR}$) frameworks ($1.38\ \text{meV/atom}$ MAE in $\Delta E$, $1.13\%$ volume MAE).
- **Collective Mechanics & Phase Transitions**:
  - **AFI (SSZ-24)**: Unconstrained internal relaxation lowers `MACE-SiO2` $K_0$ from $51.3\ \text{GPa}$ ($P6/mcc$-fixed) to $18.1\ \text{GPa}$ (DFT: $21.2\ \text{GPa}$; Exp.: $21.7 \pm 0.3\ \text{GPa}$).
  - **RHO & Unseen PWN (PST-29)**: `MACE-SiO2` reproduces the DFT open-to-collapsed enthalpy difference within **$0.3\ \text{meV/atom}$** in **RHO** (crossing at $0.20\ \text{GPa}$ vs. DFT $0.28\ \text{GPa}$) and **$0.8\ \text{meV/atom}$** in unseen **PWN**.
  - **JU-87 (18MR/3MR)**: `MACE-SiO2` predicts **negative linear compressibility** along the channel axis ($\Delta c / c_0 = +0.56\%$ from $-0.40$ to $+1.50\ \text{GPa}$), matching DFT ($+0.58\%$), whereas `DeePMD` predicts axial contraction ($-0.09\%$) and symmetry lowering to $P\bar{1}$.

---

## 2. Repository Structure

```text
github_repo/
├── README.md                  # Master documentation (this file)
├── .gitignore                 # Excludes raw/, trajectories, logs, checkpoints, POTCARs, >50 MB models
├── environment.yml            # Conda/micromamba environment for analysis & plotting
├── models/
│   ├── README.md              # Model specifications, ASE loading, & Zenodo/upstream links for foundation models
│   ├── zeolite.model          # Fine-tuned MACE-SiO2 potential (12.2 MB, epoch 41 EMA, target_head)
│   ├── zeo_model.pb           # Si-ZEO22 DeePMD comparator potential (1.5 MB)
│   └── e0s.json               # Fixed isolated-atom energies (O: -2.95291232 eV, Si: -3.87883890 eV)
├── structures/
│   ├── README.md              # Catalog of all 31 canonical .cif / .vasp / .xyz input structures & ring indexes
│   └── ...
├── training/
│   ├── README.md              # Two-stage multi-head fine-tuning protocol & Zenodo dataset pointer
│   ├── just_fit.sh            # MACE 0.3.15 fine-tuning script
│   ├── just_fit.slurm         # SLURM submission template
│   ├── e0s.json               # Isolated-atom reference energies
│   ├── valid_indices_123.txt  # Validation index record
│   ├── split_by_zeolite.py    # Dataset splitting & descriptor scripts
│   └── pretrain_replay/       # 399 MatPES r2SCAN Si-O replay configurations
├── simulations/
│   ├── README.md              # Index of all HPC simulation protocols (no trajectories/logs)
│   ├── benchmark_941/         # 941-state variable-cell FIRE+RFO relaxation script
│   ├── rho_pwn_transitions/   # RHO & PWN sequential BFGS+RFO + Im-3m branches
│   └── Test_01..Test_12/      # Clean ASE/LAMMPS simulation & SLURM templates
├── data/                      # Pre-processed tabular (.tsv, .csv, .json, .npz) datasets (< 40 MB)
│   ├── F01_dataset_rationale/ # SOAP PCA, rare-ring motif & volume span summaries
│   ├── F02_benchmark_941/     # 941-state DFT & MLFF relaxed summaries, errors, & LaTeX tables
│   ├── F05_rho_pwn/           # RHO & PWN sequential BFGS+RFO branches & DFT crossing points
│   ├── S20_calorimetry/       # r2SCAN+rVV10 vs r2SCAN calorimetry & dense polymorphs
│   ├── T00_compendium_728/    # 728-state compendium & IZA pore descriptors
│   ├── T01_NTE/               # CHA, LTA, FAU NTE summaries & experimental refs
│   ├── T03_phonons/           # LTA phonon DOS & broadened curves
│   ├── T04_bulk_modulus/      # FAU 300 K P-V fit points
│   ├── T05_RHO/               # RHO FIRE+RFO & DFT-matched RFO summaries
│   ├── T06_extra_large_pore/  # AST, BEC, LTA T4R/D4R preservation & distributions
│   ├── T07_NVE/               # FAU 10 ns NVE drift summary
│   ├── T08_T12_AFI/           # AFI 0-5 GPa compression & 300 K MD angle distributions
│   ├── T09_ITE/               # ITE (-0.40 GPa, 450 K) PoreBlazer summary
│   ├── T10_JU87/              # JU-87 3MR compression vs DFT summary
│   ├── T11_all_silica_FD/     # All-silica E vs FD & ZEO-5 summary
│   ├── T13_PST29_PWN/         # PWN 0-2 GPa branch summaries
│   ├── shear_S21/             # 89-framework shear stiffness (SP vs MIN)
│   └── toc_assets/            # Cropped VMD/structure panels for TOC graphic
├── scripts/
│   ├── drive_paths.py         # Path resolver (MACE_RAW_DIR, MACE_DATA_DIR, MACE_FIGURES_DIR)
│   ├── mace_sio2_style.py     # Unified manuscript style (use() & use_esi()) and Pulay correction
│   ├── plot_config.py         # Shared matplotlib styling wrapper
│   ├── processing/            # 14 raw -> data processing scripts + run_all_processing.py
│   └── plotting/              # 32 data -> figures scripts + run_all_plotting.py
└── figures/                   # Generated vector .pdf and 300 dpi .png manuscript & ESI figures
```

---

## 3. Quick Start

### 3.1 Environment Setup
```bash
conda env create -f environment.yml   # or: micromamba create -f environment.yml
conda activate mace-sio2
```
For GPU simulations or fine-tuning on HPC, install `mace-torch==0.3.15` (with `cuequivariance` for CUDA 12.x) and/or `deepmd-kit`.

### 3.2 Regenerate All Manuscript & ESI Figures (No Zenodo Download Required)
Pre-processed datasets are already included in `data/`, so all 32 figure scripts run out of the box:
```bash
python scripts/plotting/run_all_plotting.py
```
Outputs (`.pdf` + 300 dpi `.png`) are written to `figures/`. Override paths anytime via `MACE_DATA_DIR` / `MACE_FIGURES_DIR`.

### 3.3 Full Raw-to-Processed Reproduction (With Zenodo Bundles)
1. Download the `.tar.gz` archives from **Zenodo (`https://doi.org/10.5281/zenodo.25330389`)** and verify checksums:
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
2. Extract the desired bundles into the root of this repository:
   ```bash
   for f in *.tar.gz; do tar -xzf "$f" -C /path/to/github_repo/; done
   ```
   This populates `raw/mlff_runs/`, `raw/dft/`, `raw/baselines/`, `training_dataset/`, `training_outputs/`, and the two 79.5 MB foundation models in `models/`.
3. Re-run raw data processing:
   ```bash
   python scripts/processing/run_all_processing.py
   python scripts/plotting/run_all_plotting.py
   ```
   *(Optional `poreblazer.exe` steps skip automatically if `POREBLAZER_BIN` is unset and preserve the pre-computed tables in `data/`.)*

### 3.4 Loading `MACE-SiO2` in ASE
```python
from mace.calculators import MACECalculator

calc = MACECalculator(
    model_paths="models/zeolite.model",
    head="target_head",
    device="cuda",
    default_dtype="float64",
)
```

---

## 4. Manuscript Figure & Table Mapping

| Manuscript Item | Description | Data (`data/`) | Processing (`scripts/processing/`) | Plotting (`scripts/plotting/`) | Simulation (`simulations/`) |
| --- | --- | --- | --- | --- | --- |
| **Fig. 1** | Training dataset rationale (SOAP PCA, $P\text{--}T$ map, rare motifs, volume span) | `F01_dataset_rationale/` | `fig1_datos/` (`run_fig1.sh`) | `plot_f01_dataset_rationale.py` | — |
| **Fig. 2 / Fig. S17** | 941-state benchmark scorecard (MAE/RMSE, by pressure, CDFs) | `F02_benchmark_941/` | `benchmark_941/relax_compendium.py` | `plot_f02_benchmark_941_scorecard.py` | `benchmark_941/` |
| **Fig. 3 / Table S7** | Zero-shot transfer to 56 unseen large- & extra-large-pore topologies | `F02_benchmark_941/` | `benchmark_941/relax_compendium.py` | `plot_f03_f06_benchmark_941_si.py` | `benchmark_941/` |
| **Fig. 4 / Fig. S16** | **AFI** compression ($0\leftrightarrow 5\ \text{GPa}$, $K_0$) & 300 K MD $\mathrm{Si\text{--}O\text{--}Si}$ angles | `T08_T12_AFI/` | `process_t08_t12_afi.py` | `plot_afi_manuscript_figures.py`, `plot_t08_afi_compression_6panel.py` | `Test_08_AFI_Pressure/`, `Test_12_AFI_MD/` |
| **Fig. 5** | Pressure-induced collapse in **RHO** and unseen **PWN** (PST-29) | `F05_rho_pwn/` | `fig5_rho_pwn/` (`rho_pwn_branches.py`, `rho_crossing.py`) | `plot_f05_rho_pwn.py` | `rho_pwn_transitions/` |
| **Fig. 6** | $\Delta E$ error vs. largest essential ring size (941 states) | `F02_benchmark_941/` | `benchmark_941/relax_compendium.py` | `plot_f03_f06_benchmark_941_si.py` | `benchmark_941/` |
| **Fig. 7 / Table 2** | Negative linear compressibility & 3MR altitude in **JU-87** | `T10_JU87/` | `process_t10_ju87.py` | `plot_t10_ju87_models_vs_dft.py` | `Test_10_JU87_3MR_Pressure/` |
| **Figs. S1–S2 / Tables S1–S2** | `D4R` / `T4R` thermal preservation in **AST**, **BEC**, **LTA** | `T06_extra_large_pore/` | `process_t06_extra_large_pore.py` | `plot_t06_t4r_distributions_and_volume.py`, `plot_strain_scale_4MR_T4R.py` | `Test_06_Extra_Large_Pore/` |
| **Figs. S3–S4 / Table S3** | **LTA** harmonic phonon DOS & element-projected PDOS | `T03_phonons/` | `process_t03_phonons.py` | `plot_test03_phonons_lorentzian.py` | `Test_03_Phonons/` |
| **Fig. S5 / Table S4** | **FAU** 300 K isothermal bulk modulus | `T04_bulk_modulus/` | `process_t04_bulk_modulus.py` | `plot_fau_bulk_modulus_coherent.py` | `Test_04_Bulk_Modulus/` |
| **Figs. S6–S8 / Table S5** | Negative thermal expansion in **CHA**, **LTA**, and **FAU** | `T01_NTE/` | `process_t01_nte.py` | `plot_t01_cha_cell_parameters.py`, `plot_t01_lta_thermal_expansion.py`, `plot_fau_isotropic_expansion.py` | `Test_01_Thermal_Expansion/` |
| **Figs. S9–S11** | Compendium Si–O / O–Si–O / Si–O–Si geometry & pore classification | `T00_compendium_728/` | `process_t00_compendium.py`, `process_t00_poreblazer.py` | `plot_compendium_geometry_and_rings.py`, `plot_figure1_geometric_classification.py` | `benchmark_941/` |
| **Figs. S12–S14** | 0 GPa & multi-pressure $\Delta E/\Delta H$ vs. FD & ring errors by pressure | `F02_benchmark_941/` | `benchmark_941/relax_compendium.py` | `plot_f03_f06_benchmark_941_si.py` | `benchmark_941/` |
| **Fig. S15** | Shear stiffness softening ($k_{\min}$ vs. $k_{\mathrm{SP}}$) across 89 frameworks | `shear_S21/` | `process_shear_s21.py` | `plot_shear_stiffness_scaling.py` | — (DFT in Zenodo `07_raw_dft_*`) |
| **Fig. S18** | $\mathrm{r}^2$SCAN+rVV10 vs. $\mathrm{r}^2$SCAN against experimental calorimetry | `S20_calorimetry/` | `calorimetry/` | `plot_s20_calorimetry.py` | — |

---

## 5. Visualization & Model Conventions

- **`MACE-SiO2`**: `#ff7f0e` (orange, circle `o`)
- **`DeePMD`**: `#1f77b4` (blue, diamond `D`)
- **`MACE-MP-0`**: `#2ca02c` (green, triangle-down `v`)
- **`MACE-MatPES-r2SCAN-0`** (parent): `#9467bd` (purple, square `s`)
- **`DFT (r2SCAN+rVV10)`**: `#000000` (black, open circle `o`)
- **Pulay stress correction**: 700 eV VASP training/transition DFT pressures include $P_{\mathrm{conv}} = P_{\mathrm{nom}} + 0.013\,\mathrm{FD}$ ($\mathrm{GPa}$ per $\mathrm{T}/1000\ \text{\AA}^3$).

---

## 6. Licensing & Proprietary Exclusions

- All code and scripts in this repository are released under an open-source license (add `LICENSE` before public release).


## 7. Acknowledgements

This work was supported by grants `RYC2022-036070-I` (`MICIU/AEI/10.13039/501100011033` and ESF+) and `PREP2022-000273` (`Ministerio de Ciencia, Innovación y Universidades`). Computing resources were provided by CICA, C3UPO (Universidad Pablo de Olavide), and Queen Mary's Apocrita HPC facility (`http://doi.org/10.5281/zenodo.438045`).
