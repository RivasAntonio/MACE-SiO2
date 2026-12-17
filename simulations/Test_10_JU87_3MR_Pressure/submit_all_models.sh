#!/bin/bash
# =============================================================================
# Helper script to submit JU-87 3MR Pressure Benchmark jobs to the SLURM cluster
# =============================================================================

MODE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo "Submitting JU-87 3MR Pressure Benchmark to C3UPO (Mode: $MODE)"
echo "Directory: $PWD"
echo "=========================================================="

if [ "$MODE" == "all" ] || [ "$MODE" == "c3upo" ] || [ "$MODE" == "unified" ]; then
    echo "Submitting single unified sequential job on C3UPO (send_c3upo_gpu.slurm)..."
    sbatch send_c3upo_gpu.slurm
elif [ "$MODE" == "parallel" ]; then
    echo "Submitting 3 independent parallel GPU jobs on C3UPO..."
    (cd "$SCRIPT_DIR/../../SiO2-FT/Test_10_JU_Pressure" && sbatch send_c3upo_gpu.slurm)
    (cd "$SCRIPT_DIR/../../MACE-m0/Test_10_JU_Pressure" && sbatch send_c3upo_gpu.slurm)
    (cd "$SCRIPT_DIR/../../DeepMD/Test_10_JU_Pressure" && sbatch send_c3upo_gpu.slurm)
elif [ "$MODE" == "mace_sio2" ] || [ "$MODE" == "sio2" ]; then
    (cd "$SCRIPT_DIR/../../SiO2-FT/Test_10_JU_Pressure" && sbatch send_c3upo_gpu.slurm)
elif [ "$MODE" == "mace_m0" ] || [ "$MODE" == "m0" ]; then
    (cd "$SCRIPT_DIR/../../MACE-m0/Test_10_JU_Pressure" && sbatch send_c3upo_gpu.slurm)
elif [ "$MODE" == "deepmd" ]; then
    (cd "$SCRIPT_DIR/../../DeepMD/Test_10_JU_Pressure" && sbatch send_c3upo_gpu.slurm)
else
    echo "Usage: ./submit_all_models.sh [all|parallel|mace_sio2|mace_m0|deepmd]"
    exit 1
fi

echo ""
echo "Jobs submitted. Check status with: squeue -u $USER"
