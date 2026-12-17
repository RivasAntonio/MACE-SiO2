#!/bin/bash
#SBATCH --job-name=mlff_vac
#SBATCH -o mlff_vac.out
#SBATCH -e mlff_vac.err
#SBATCH -p gpu_v100_week2
#SBATCH --qos=pweek2
#SBATCH --gres=gpu:1
#SBATCH -n 8
#SBATCH --cpus-per-gpu=8
#SBATCH --time=14-00:00:00
#SBATCH -w nodo45

set -euo pipefail

# Initialize micromamba and activate environment
# Activate your MACE 0.3.15 environment (e.g., micromamba activate mace_env)

export PYTORCH_ALLOC_CONF=expandable_segments:True
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

# Prepare target dataset
mace_prepare_data \
  --train_file="./splits/train.xyz" \
  --test_file="./splits/test.xyz" \
  --valid_file="./splits/val.xyz" \
  --atomic_numbers="[8, 14]" \
  --r_max=7.0 \
  --h5_prefix="processed_data/ft_" \
  --compute_statistics \
  --energy_key="REF_energy" \
  --forces_key="REF_forces" \
  --stress_key="REF_stress" \
  --E0s="e0s.json"

# Prepare pretrain replay dataset
mace_prepare_data \
  --train_file="./pretrain_replay/selected-zeolites.xyz" \
  --atomic_numbers="[8, 14]" \
  --r_max=7.0 \
  --h5_prefix="processed_data/pt_" \
  --energy_key="MATPES_energy" \
  --forces_key="MATPES_forces" \
  --stress_key="stress" \
  --E0s="foundation"

# JSON configuration for multi-head training
export HEADS_JSON="{
  \"target_head\": {
    \"train_file\": \"./processed_data/ft_train/\",
    \"valid_file\": \"./processed_data/ft_val/\",
    \"test_dir\": \"./processed_data/ft_test/\",
    \"E0s\": \"e0s.json\",
    \"energy_key\": \"REF_energy\",
    \"forces_key\": \"REF_forces\",
    \"stress_key\": \"REF_stress\"
  },
  \"pt_head\": {
    \"train_file\": \"./processed_data/pt_train/\",
    \"valid_file\": \"./processed_data/pt_val/\",
    \"test_dir\": \"./processed_data/pt_test/\",
    \"E0s\": \"foundation\",
    \"energy_key\": \"MATPES_energy\",
    \"forces_key\": \"MATPES_forces\",
    \"stress_key\": \"stress\"
  }
}"

# Run multi-head fine-tuning
mace_run_train \
 --name="ft_SiO2_MD_multihead" \
 --atomic_numbers="[8, 14]" \
 --foundation_model="./foundation_model/MACE-matpes-r2scan-omat-ft.model" \
 --multiheads_finetuning=True \
 --heads "$HEADS_JSON" \
 --enable_cueq=True \
 --checkpoints_dir='./outputs/checkpoints' \
 --results_dir='./outputs/results' \
 --log_dir='./outputs/logs' \
 --model_dir='./outputs/models' \
 --r_max=7.0 \
 --compute_forces=True \
 --compute_stress=True \
 --energy_weight=10.0 \
 --forces_weight=1.0 \
 --stress_weight=1.0 \
 --E0s="e0s.json" \
 --ema \
 --ema_decay=0.999 \
 --batch_size=4 \
 --max_num_epochs=60 \
 --plot=True \
 --plot_frequency=1 \
 --eval_interval=1 \
 --error_table="PerAtomMAE" \
 --loss="universal" \
 --weight_decay=1e-8 \
 --save_cpu \
 --device=cuda \
 --enable_cueq=True \
 --restart_latest

exit 0
