# Trained & Comparator Interatomic Potentials

This directory contains the compact domain-specialized potentials (< 20 MB) directly in GitHub, while the larger foundation models (79.5 MB each) are archived in **Zenodo (`01_models_and_training_configs.tar.gz`)** and upstream MACE releases.

| Model | Label in Manuscript | File | Location | Size | Notes |
| --- | --- | --- | --- | --- | --- |
| **`MACE-SiO2`** | `MACE-SiO2` | `zeolite.model` | GitHub (`models/`) | 12.2 MB | Multi-head fine-tuned from `MACE-MatPES-r2SCAN-0` (epoch 41 EMA, `target_head`, 657,758 params, $r_{\mathrm{cut}}=6.0\ \text{\AA}$) |
| **`DeePMD`** | `DeePMD` | `zeo_model.pb` | GitHub (`models/`) | 1.5 MB | Si-ZEO22 Deep Potential (`se_e2_a`, PBE-D3BJ) from Sours et al. (2023) |
| **`MACE-MP-0`** | `MACE-MP-0` | `mace_agnesi_medium.model` | Zenodo (`01_models_and_training_configs.tar.gz`) | 79.5 MB | Universal PBE+U MACE-MP-0 medium foundation model (`mace-foundations`) |
| **`MACE-MatPES-r2SCAN-0`** | `MACE-MatPES-r2SCAN` (parent) | `MACE-matpes-r2scan-omat-ft.model` | Zenodo (`01_models_and_training_configs.tar.gz`) | 79.5 MB | Parent foundation model trained on MatPES r$^2$SCAN (`mace-foundations`) |

## Loading `MACE-SiO2` in ASE

Always specify `head="target_head"` and `default_dtype="float64"`:

```python
from mace.calculators import MACECalculator

calc = MACECalculator(
    model_paths="models/zeolite.model",
    head="target_head",
    device="cuda",
    default_dtype="float64",
)
```

Fixed isolated-atom reference energies used by `target_head` (`e0s.json`):
- `O` ($Z=8$): `-2.95291232` eV
- `Si` ($Z=14$): `-3.87883890` eV

## Obtaining Comparator Foundation Models

Extract `01_models_and_training_configs.tar.gz` from Zenodo into the repository root, or download directly via `mace.calculators.mace_mp` / [ACEsuit/mace-foundations](https://github.com/ACEsuit/mace-foundations).
