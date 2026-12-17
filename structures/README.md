# Crystallographic Input & Benchmark Structures

Canonical crystallographic input structures (`.cif`, `.vasp`, `.xyz`, `.extxyz`) and ring-atom index tables (`.tsv`) used across the simulation and analysis suites.

| File | Framework / Polymorph | Usage |
| --- | --- | --- |
| `AFI_IZA.cif`, `AFI_112.cif`, `AFI_222.cif`, `AFI_223.cif`, `AFI_linear_CONTCAR.vasp` | **AFI** (SSZ-24) | High-pressure EOS (`Test_08`), 300 K MD (`Test_12`), and supercell benchmarks |
| `AST_D4R.cif`, `AST_T4R.cif` | **AST** | D4R / T4R secondary building unit thermal stability (`Test_06`) |
| `BEC_D4R.cif`, `BEC_T4R.cif` | **BEC** | D4R / T4R thermal stability (`Test_06`) |
| `CHA.cif` | **CHA** (Chabazite) | Anisotropic NTE MD (`Test_01`) |
| `FAU.cif`, `FAU_dft_frame0.xyz` | **FAU** (Faujasite) | NTE MD (`Test_01`), 300 K bulk modulus (`Test_04`), 10 ns NVE (`Test_07`) |
| `ITE.cif` | **ITE** (ITQ-3) | Anisotropic negative-pressure NPT (`Test_09`) |
| `JU-87_supercell_112_POSCAR.vasp` | **JU-87** (18MR/3MR, $1\times 1\times 2$) | Negative linear compressibility & 3MR preservation (`Test_10`) |
| `LTA.cif`, `LTA_RFO.cif`, `LTA_D4R.cif`, `LTA_T4R.cif` | **LTA** | NTE (`Test_01`), Phonopy harmonic DOS (`Test_03`), D4R/T4R stability (`Test_06`) |
| `MFI_monoclinic.cif` | **MFI** (Silicalite-1) | Bulk modulus (`Test_04`) |
| `PWN.cif`, `PWN_IZA.cif`, `RHO_isoreticular_G2_SG_P1.cif` | **PWN** (PST-29, 720 atoms) | Pressure-induced collapse (`Test_13`, `rho_pwn_transitions`) |
| `RHO_IZA.cif`, `RHO_I3m3.cif`, `RHO_I43m.cif`, `RHO_8MR_indexes.tsv`, `RHO_IZA_8MR_indexes.tsv` | **RHO** | Pressure-induced $Im\bar{3}m \to I\bar{4}3m$ collapse (`Test_05`, `rho_pwn_transitions`) |
| `rho_pwn_starts.extxyz` | **RHO** & **PWN** | Starting centric & collapsed DFT structures for sequential BFGS+RFO branches |
| `ZEO-5.vasp`, `ZEO-5_dft_frame0.xyz` | **HZF** (ZEO-5, 20MR/16MR) | Extra-large-pore 0 GPa minimization (`Test_11`) |
| `coesite.cif` | Coesite | Dense $\mathrm{SiO_2}$ polymorph reference |
