#!/usr/bin/env python3
"""
Calculate Zeolite Structural, Volumetric, Energetic, and Density Properties per Simulation Pressure

Extracts all DFT configurations from training/dft_dataset/all.xyz (or the partitioned framework xyz files)
and computes ensemble properties grouped by (Category, Framework, Simulation_Pressure_GPa):
  - Mean cell volume <V> and standard deviation sigma_V
  - Volume dispersion % (sigma_V / <V> * 100)
  - Normalized volume per Si atom (<V> / N_Si)
  - Tetrahedral framework density FD (T / 1000 Å³) mean and std
  - Potential energy per atom (eV/atom) mean and std
  - Topological properties (Max ring, Cavity diameter, Pore opening, Channel dimensionality)

Outputs:
  training/dft_dataset/zeolite_properties_per_pressure.tsv
"""

import re
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd


def parse_and_compute_per_pressure_properties(base_dir=None):
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent

    categories = ["dense_phases", "small-medium-pore", "large-extra-large-pore"]
    summary_path = base_dir / "zeolite_framework_densities_and_cavities.tsv"
    
    meta_dict = {}
    if summary_path.exists():
        df_meta = pd.read_csv(summary_path, sep="\t")
        meta_dict = df_meta.set_index("Framework").to_dict(orient="index")

    source_pattern = re.compile(r"source=(\S+)")
    press_pattern = re.compile(r"pressure_(negat|posit)_([0-9\.]+)GPa")
    energy_pattern = re.compile(r"energy=([-\d\.]+)")
    lattice_pattern = re.compile(r'Lattice="([^"]+)"')

    data_by_zeo_press = defaultdict(lambda: {
        "volumes": [],
        "energies": [],
        "natoms": None,
        "nsi": None
    })

    print("Parsing DFT configurations grouped by (Framework, Pressure)...")
    for cat in categories:
        cat_dir = base_dir / cat
        if not cat_dir.exists():
            continue
        zeo_dirs = sorted([d for d in cat_dir.iterdir() if d.is_dir()])
        for zdir in zeo_dirs:
            zname = zdir.name
            xyz_file = zdir / f"{zname}.xyz"
            if not xyz_file.exists():
                continue

            with open(xyz_file, "r") as f:
                while True:
                    line_natoms = f.readline()
                    if not line_natoms:
                        break
                    natoms = int(line_natoms.strip())
                    comment = f.readline()

                    # Parse pressure
                    m_src = source_pattern.search(comment)
                    p_val = 0.0
                    if m_src:
                        src = m_src.group(1)
                        m_p = press_pattern.search(src)
                        if m_p:
                            sign = -1.0 if m_p.group(1) == "negat" else 1.0
                            p_val = round(float(m_p.group(2)) * sign, 2)

                    # Parse energy
                    m_e = energy_pattern.search(comment)
                    energy = float(m_e.group(1)) if m_e else None

                    # Parse lattice / cell volume
                    m_lat = lattice_pattern.search(comment)
                    if m_lat:
                        lat_vals = [float(x) for x in m_lat.group(1).split()]
                        cell_matrix = np.array(lat_vals).reshape(3, 3)
                        vol = abs(np.linalg.det(cell_matrix))
                    else:
                        vol = None

                    n_si = 0
                    for _ in range(natoms):
                        atom_line = f.readline()
                        if atom_line.startswith("Si"):
                            n_si += 1

                    key = (cat, zname, p_val)
                    if vol is not None:
                        data_by_zeo_press[key]["volumes"].append(vol)
                    if energy is not None:
                        data_by_zeo_press[key]["energies"].append(energy)
                    data_by_zeo_press[key]["natoms"] = natoms
                    data_by_zeo_press[key]["nsi"] = n_si

    rows = []
    for (cat, zname, p_val), d in sorted(data_by_zeo_press.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        vols = np.array(d["volumes"])
        energies = np.array(d["energies"])
        natoms = d["natoms"]
        nsi = d["nsi"]
        n_frames = len(vols)

        vol_mean = np.mean(vols)
        vol_std = np.std(vols)
        vol_std_pct = (vol_std / vol_mean) * 100.0 if vol_mean > 0 else 0.0

        vol_per_si_mean = vol_mean / nsi
        vol_per_si_std = vol_std / nsi

        fd_array = (nsi / vols) * 1000.0
        fd_mean = np.mean(fd_array)
        fd_std = np.std(fd_array)

        e_per_atom_mean = np.mean(energies) / natoms if len(energies) > 0 else np.nan
        e_per_atom_std = np.std(energies) / natoms if len(energies) > 0 else np.nan
        e_per_si_mean = np.mean(energies) / nsi if len(energies) > 0 else np.nan

        # Metadata
        meta = meta_dict.get(zname, {})
        fd_iza = meta.get("FD_IZA_T_per_1000A3", np.nan)
        ring_max = meta.get("Ring_Max", "")
        d_cav = meta.get("D_cavity_A", np.nan)
        d_pore = meta.get("D_pore_A", np.nan)
        channel_dim = meta.get("Channel_Dim", "")

        rows.append({
            "Category": cat,
            "Framework": zname,
            "Pressure_GPa": f"{p_val:+.2f}",
            "Pressure_val_GPa": p_val,
            "N_frames": n_frames,
            "N_atoms": natoms,
            "N_Si": nsi,
            "Volume_Mean_A3": vol_mean,
            "Volume_Std_A3": vol_std,
            "Volume_Std_pct": vol_std_pct,
            "Vol_per_Si_Mean_A3": vol_per_si_mean,
            "Vol_per_Si_Std_A3": vol_per_si_std,
            "FD_Mean_T_per_1000A3": fd_mean,
            "FD_Std_T_per_1000A3": fd_std,
            "FD_IZA_T_per_1000A3": fd_iza,
            "Energy_per_atom_Mean_eV": e_per_atom_mean,
            "Energy_per_atom_Std_eV": e_per_atom_std,
            "Energy_per_Si_Mean_eV": e_per_si_mean,
            "Ring_Max": ring_max,
            "D_cavity_A": d_cav,
            "D_pore_A": d_pore,
            "Channel_Dim": channel_dim
        })

    df = pd.DataFrame(rows)
    out_tsv = base_dir / "zeolite_properties_per_pressure.tsv"
    df.to_csv(out_tsv, sep="\t", index=False)
    print(f"Successfully generated {out_tsv} ({len(df)} conditions across {len(set(df['Framework']))} frameworks).")
    return df


if __name__ == "__main__":
    parse_and_compute_per_pressure_properties()
