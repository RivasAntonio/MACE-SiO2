#!/bin/bash
# Regenerates every intermediate of Figure 1 from the raw data and draws the figure (about 20 min on 2 cores).
# Raw data folder: PM_ROOT (default /mnt/user-data/uploads/Pressure_multihead; on rubia ~/simul/mace/Pressure_multihead).
set -e
for s in read_iza read_ours sp_frames geom_compare env_map env_pca slim_env_pca motifs_iza motifs_ours motif_stats2 panel_d_volumes; do
  echo "=== $s $(date +%T)"; python3 $s.py > log_$s.txt 2>&1; tail -3 log_$s.txt
done
python3 make_fig1.py --no-f
echo "=== done $(date +%T)"
