# Multi-Head Fine-Tuning Protocol (`MACE-SiO2`)

This directory contains the fine-tuning scripts, isolated-atom energies, dataset split scripts, and MatPES replay subset used to train **`MACE-SiO2`** with **MACE 0.3.15**.

## Contents

- `just_fit.sh` / `just_fit.slurm`: MACE multi-head fine-tuning commands and SLURM submission template (`mace_prepare_data` + `mace_run_train` with `--multiheads_finetuning=True`, `--loss="universal"`, `--ema_decay=0.999`, `--batch_size=4`).
- `e0s.json`: Fixed isolated-atom energies (`O`: `-2.95291232` eV, `Si`: `-3.87883890` eV).
- `valid_indices_123.txt`: Validation index record.
- `split_by_zeolite.py`, `calc_properties_per_pressure.py`, `calc_zeolite_pore_volume_surface_area.py`: Dataset splitting and structural descriptor utilities.
- `pretrain_replay/`: 399 MatPES r$^2$SCAN Si–O configurations (`selected-zeolites.xyz`, `selected-zeolites_SiO2.xyz`, `filter_SiO2.py`) used for the replay head (`pt_head`).

## Two-Stage Fine-Tuning Summary

1. **Stage 1 (epochs 0–39, Data set A)**: 22,655 configurations across 29 structures with loss weights $w_E : w_F : w_\sigma = 1 : 10 : 10$.
2. **Stage 2 (epochs 40–41, Data set B)**: Full 26,507 configurations across 31 structures (27 zeolites + 4 dense polymorphs; 80:10:10 split into 21,205 train / 2,650 val / 2,652 test) with loss weights $w_E : w_F : w_\sigma = 10 : 1 : 1$.
3. **Production checkpoint**: Epoch 41 EMA weights (`models/zeolite.model`), evaluated via `target_head`.

## Full Training `.xyz` Splits

The full r$^2$SCAN+rVV10 training/validation/test splits (`train.xyz`, `val.xyz`, `test.xyz`, ~506 MB total) and training logs/checkpoints are hosted on Zenodo (`02_training_dataset_r2SCAN_rVV10.tar.gz` and `08_training_logs_and_checkpoints.tar.gz`). Extract `02_training_dataset_r2SCAN_rVV10.tar.gz` before running `just_fit.sh`.
