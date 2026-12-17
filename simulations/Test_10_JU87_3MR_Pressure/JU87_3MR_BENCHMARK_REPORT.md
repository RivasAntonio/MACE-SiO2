# Test 10: JU-87 (3MR) Out-of-Distribution Pressure Benchmark Report

## 1. Benchmark Overview
- **Framework**: JU-87 (supercell 112: 204 atoms, 68 Si, 136 O)
- **Topological Feature**: 12 3-membered rings (3MR) with highly strained Si-O-Si angles (~130°-135°)
- **Pressure Domain**: 5 hydrostatic pressures (-0.40, -0.20, 0.00, +1.00, +1.50 GPa)
- **Evaluated Models**: MACE-SiO2 (orange), DeepMD (blue), MACE-m0 (green) vs. DFT reference (black)

## 2. DFT Reference Dataset

| Pressure_Label   |   Pressure_GPa |   Volume_ang3 |   Volume_per_atom_ang3 |   FD_Si_T_per_1000ang3 |   Energy_per_atom_eV |   Delta_E_strain_meV |   Rings_3MR_count |   Delta_3MR_ang | Space_Group   |
|:-----------------|---------------:|--------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|------------------:|----------------:|:--------------|
| negat_00.40GPa   |           -0.4 |       4457.01 |                21.8481 |                15.2569 |             -9.71496 |            0.0649874 |                12 |      0.00413508 | P6_3/m (176)  |
| negat_00.20GPa   |           -0.2 |       4418.02 |                21.657  |                15.3915 |             -9.71507 |           -0.0460016 |                12 |      0.00435819 | P6_3/m (176)  |
| posit_00.00GPa   |            0   |       4386.53 |                21.5026 |                15.502  |             -9.71503 |            0         |                12 |      0.00480281 | P6_3/m (176)  |
| posit_01.00GPa   |            1   |       4140.75 |                20.2978 |                16.4222 |             -9.70997 |            5.05318   |                12 |      0.00599746 | P6_3/m (176)  |
| posit_01.50GPa   |            1.5 |       4028.71 |                19.7486 |                16.8789 |             -9.70503 |            9.99166   |                12 |      0.00624501 | P6_3/m (176)  |

## 3. Comparative Error Metrics vs. DFT

| Model     | Pressure_Label   |   Pressure_GPa |   Delta_V_percent |   Delta_FD_Si |   abs_Delta_E_strain_meV |   abs_Delta_E_raw_meV |   Rings_3MR_ML |   Delta_3MR_ML_ang |   Delta_Delta_3MR_ang | Space_Group_DFT   | Space_Group_ML   |
|:----------|:-----------------|---------------:|------------------:|--------------:|-------------------------:|----------------------:|---------------:|-------------------:|----------------------:|:------------------|:-----------------|
| MACE-SiO2 | negat_00.40GPa   |           -0.4 |         0.179641  |   -0.0273584  |                0.387941  |               6.82818 |             12 |         0.0049591  |           0.000824022 | P6_3/m (176)      | P6_3/m (176)     |
| MACE-SiO2 | negat_00.20GPa   |           -0.2 |         0.245367  |   -0.0376732  |                0.169647  |               7.04648 |             12 |         0.00493242 |           0.000574222 | P6_3/m (176)      | P6_3/m (176)     |
| MACE-SiO2 | posit_00.00GPa   |            0   |         0.0223688 |   -0.00346683 |                0         |               7.21613 |             12 |         0.00492376 |           0.000120951 | P6_3/m (176)      | P6_3/m (176)     |
| MACE-SiO2 | posit_01.00GPa   |            1   |         0.514001  |   -0.0839783  |                1.57947   |               8.79559 |             12 |         0.00525887 |          -0.000738591 | P6_3/m (176)      | P6_3/m (176)     |
| MACE-SiO2 | posit_01.50GPa   |            1.5 |         0.436256  |   -0.0733151  |                2.08506   |               9.30119 |             12 |         0.00409573 |          -0.00214927  | P6_3/m (176)      | P6_3/m (176)     |
| DeepMD    | negat_00.40GPa   |           -0.4 |         2.88051   |   -0.42717    |                0.493733  |            1712.32    |             12 |         0.00371281 |          -0.000422269 | P6_3/m (176)      | P6_3/m (176)     |
| DeepMD    | negat_00.20GPa   |           -0.2 |         2.78779   |   -0.417446   |                0.167473  |            1711.99    |             12 |         0.00607897 |           0.00172078  | P6_3/m (176)      | P-1 (2)          |
| DeepMD    | posit_00.00GPa   |            0   |         2.342     |   -0.354748   |                0         |            1711.83    |             12 |         0.0094829  |           0.00468009  | P6_3/m (176)      | P6_3/m (176)     |
| DeepMD    | posit_01.00GPa   |            1   |         1.15979   |   -0.188279   |                0.209738  |            1711.62    |             12 |         0.00484058 |          -0.00115688  | P6_3/m (176)      | P-1 (2)          |
| DeepMD    | posit_01.50GPa   |            1.5 |         0.608496  |   -0.102086   |                0.0423118 |            1711.87    |             12 |         0.00732585 |           0.00108084  | P6_3/m (176)      | P-1 (2)          |
| MACE-m0   | negat_00.40GPa   |           -0.4 |         3.68521   |   -0.542264   |                0.240341  |            1825.04    |             12 |         0.00494696 |           0.000811879 | P6_3/m (176)      | P6_3/m (176)     |
| MACE-m0   | negat_00.20GPa   |           -0.2 |         4.03902   |   -0.597532   |                0.124127  |            1824.93    |             12 |         0.00553064 |           0.00117244  | P6_3/m (176)      | P6_3/m (176)     |
| MACE-m0   | posit_00.00GPa   |            0   |         4.19754   |   -0.624489   |                0         |            1824.8     |             12 |         0.00618261 |           0.00137979  | P6_3/m (176)      | P6_3/m (176)     |
| MACE-m0   | posit_01.00GPa   |            1   |         5.68557   |   -0.883463   |                1.73765   |            1823.06    |             12 |         0.0117788  |           0.00578133  | P6_3/m (176)      | P6_3/m (176)     |
| MACE-m0   | posit_01.50GPa   |            1.5 |         5.77183   |   -0.921057   |                2.29393   |            1822.51    |             12 |         0.0140051  |           0.00776006  | P6_3/m (176)      | P6_3/m (176)     |

## 4. Key Scientific Observations & Synthesis

### 4.1 Quantitative Performance Summary
- **MACE-SiO2**:
  - Volumetric MAE: `0.280%`
  - Framework Density MAE: `0.0452 Si/1000 Å³`
  - Strain Energy MAE: `0.844 meV/atom`
  - Raw Potential Energy MAE: `7.838 meV/atom` (shares identical VASP POTCAR reference zero)
  - 3MR Ring Distortion MAE ($\Delta_3$): `0.00088 Å`
  - 3MR Preservation: `100% (12/12 intact across all P)`
  - Crystallographic Space Group Stability: `Strictly preserved P6_3/m (176)`

- **DeepMD**:
  - Volumetric MAE: `1.956%`
  - Framework Density MAE: `0.2979 Si/1000 Å³`
  - Strain Energy MAE: `0.183 meV/atom`
  - 3MR Ring Distortion MAE ($\Delta_3$): `0.00181 Å`
  - 3MR Preservation: `100% (12/12 intact across all P)`
  - Crystallographic Space Group Stability: `Symmetry breaking observed`

- **MACE-m0**:
  - Volumetric MAE: `4.676%`
  - Framework Density MAE: `0.7138 Si/1000 Å³`
  - Strain Energy MAE: `0.879 meV/atom`
  - 3MR Ring Distortion MAE ($\Delta_3$): `0.00338 Å`
  - 3MR Preservation: `100% (12/12 intact across all P)`
  - Crystallographic Space Group Stability: `Strictly preserved P6_3/m (176)`

### 4.2 Detailed Scientific Insights
1. **3MR Topological Preservation (100% Intact)**:
   - All three models successfully preserve all 12 3-membered rings across both tensile (-0.40 GPa) and compressive (+1.50 GPa) regimes, without ring-opening or coordination changes.

2. **MACE-SiO2 Outstanding Out-of-Distribution Fidelity**:
   - Displays near-flawless volumetric agreement with DFT (MAE = 0.28%, volume error at 0 GPa is merely +0.02%).
   - Maintains exact hexagonal $P6_3/m$ (176) symmetry at every single pressure point.
   - Raw energy MAE of only 7.85 meV/atom relative to DFT, demonstrating exceptional transferability on acute 3MR angles absent from the main training set.

3. **DeepMD Symmetry-Breaking Artefact**:
   - While reproducing strain energy accurately (strain MAE = 0.19 meV/atom), DeepMD undergoes spontaneous symmetry breaking from hexagonal $P6_3/m$ to triclinic $P\bar{1}$ at -0.20, +1.00, and +1.50 GPa.
   - Underestimates density at 0 GPa (+2.34% volume expansion), converging closer to DFT volume under high compression (+0.61% at 1.5 GPa).

4. **MACE-m0 Foundation Baseline Overestimation**:
   - The zero-shot Agnesi medium foundation model preserves $P6_3/m$ symmetry and all 12 3MRs, but exhibits a systematic volume expansion (+3.69% to +5.77%).
   - Under compression (+1.0 and +1.5 GPa), 3MR distortion $\Delta_3$ increases to ~0.014 Å (more than double the DFT value of 0.0062 Å), confirming the decisive benefit of domain fine-tuning in MACE-SiO2.
