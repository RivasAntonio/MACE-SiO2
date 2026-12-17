#!/usr/bin/env python3
"""
Plot global energy distribution, energy density distributions, and error vs pore size
correlation across the 728-structure compendium benchmark using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, pearsonr, spearmanr

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR


def main():
    st.use()
    comp_dir = DATA_DIR / "T00_compendium_728"
    df_geom = pd.read_csv(comp_dir / "T10_3model_geometry_and_rings_summary.tsv", sep="\t")
    df_iza = pd.read_csv(comp_dir / "iza_zeolite_pore_descriptors.tsv", sep="\t")
    df_geom = pd.merge(df_geom, df_iza, on="Topology", how="left")

    x_dft = df_geom["DFT_Energy_per_atom_eV"].to_numpy()
    y_mace = df_geom["MACE-SiO2_Energy_per_atom_eV"].to_numpy()
    err = df_geom["MACE-SiO2_abs_dE_meV"].to_numpy()
    v_at_dft = df_geom["DFT_Volume_ang3"] / df_geom["Num_Atoms"]
    v_at_mace = df_geom["MACE-SiO2_Volume_ang3"] / df_geom["Num_Atoms"]
    norm = mcolors.Normalize(vmin=0.0, vmax=10.0)
    cmap = plt.colormaps["RdYlGn_r"]

    # 1. Global energy distribution & parity (MACE-SiO2 vs DFT, 2x2)
    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.6))

    ax = axes[0, 0]
    grid = np.linspace(min(x_dft.min(), y_mace.min()) - 0.01, max(x_dft.max(), y_mace.max()) + 0.01, 300)
    ax.plot(grid, gaussian_kde(x_dft)(grid), color="black", lw=1.3, label=st.MODELS["dft"]["label"])
    ax.plot(grid, gaussian_kde(y_mace)(grid), color=st.MODELS["sio2"]["color"], lw=1.2, ls="--", label=st.MODELS["sio2"]["label"])
    ax.set_xlabel("aligned energy (eV/atom)")
    ax.set_ylabel("probability density")
    ax.legend(fontsize=6.2)

    ax = axes[0, 1]
    lims = [min(x_dft.min(), y_mace.min()) - 0.01, max(x_dft.max(), y_mace.max()) + 0.01]
    ax.plot(lims, lims, "k-", lw=0.9)
    sc = ax.scatter(x_dft, y_mace, c=err, cmap=cmap, norm=norm, s=10, alpha=0.82)
    fig.colorbar(sc, ax=ax, label=r"$|\Delta E|$ (meV/atom)")
    ax.set_xlabel("DFT energy (eV/atom)")
    ax.set_ylabel(r"MACE-SiO$_2$ energy (eV/atom)")

    ax = axes[1, 0]
    ax.scatter(v_at_dft, x_dft, color="black", s=8, alpha=0.55, label=st.MODELS["dft"]["label"])
    ax.scatter(v_at_mace, y_mace, c=err, cmap=cmap, norm=norm, s=10, alpha=0.82, label=st.MODELS["sio2"]["label"])
    ax.set_xlabel(r"volume per atom ($\mathrm{\AA}^3$/atom)")
    ax.set_ylabel("energy (eV/atom)")
    ax.legend(fontsize=6.2)

    ax = axes[1, 1]
    ax.hist(err, bins=35, color=st.MODELS["sio2"]["color"], alpha=0.75, edgecolor="white", lw=0.4)
    ax.set_xlabel(r"$|\Delta E|$ (meV/atom)")
    ax.set_ylabel("count")

    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])

    st.save(fig, str(FIGURES_DIR / "T_10_global_energy_distribution_mace_vs_dft"))
    plt.close(fig)

    # 2. Energy density distributions (single column)
    fig, ax = plt.subplots(figsize=(st.W1, 2.6))
    ed_dft = df_geom["DFT_Energy_per_atom_eV"] / v_at_dft
    ed_grid = np.linspace(ed_dft.min() - 0.05, ed_dft.max() + 0.05, 300)
    ax.plot(ed_grid, gaussian_kde(ed_dft)(ed_grid), color="black", lw=1.3, label=st.MODELS["dft"]["label"])
    for raw_key, st_key in [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]:
        v_at_m = df_geom[f"{raw_key}_Volume_ang3"] / df_geom["Num_Atoms"]
        ed_m = df_geom[f"{raw_key}_Energy_per_atom_eV"] / v_at_m
        ax.plot(ed_grid, gaussian_kde(ed_m)(ed_grid), color=st.MODELS[st_key]["color"], lw=1.2, label=st.MODELS[st_key]["label"])
    ax.set_xlabel(r"energy density $\rho_E$ (eV/$\mathrm{\AA}^3$)")
    ax.set_ylabel("probability density")
    ax.legend(fontsize=6.5)
    st.save(fig, str(FIGURES_DIR / "T_10_energy_density_distributions"))
    plt.close(fig)

    # 3. Error vs pore size correlation (1x2)
    fig, axes = plt.subplots(1, 2, figsize=(st.W2, 2.7))
    for idx, (ax, col_x, xlab) in enumerate([
        (axes[0], "Largest_Free_Sphere_Df_ang", r"largest free sphere $D_f$ ($\mathrm{\AA}$)"),
        (axes[1], "Largest_Included_Sphere_Di_ang", r"largest included sphere $D_i$ ($\mathrm{\AA}$)"),
    ]):
        sub = df_geom.dropna(subset=[col_x, "MACE-SiO2_abs_dE_meV"])
        r_val, _ = pearsonr(sub[col_x], sub["MACE-SiO2_abs_dE_meV"])
        rho_val, _ = spearmanr(sub[col_x], sub["MACE-SiO2_abs_dE_meV"])
        ax.scatter(
            sub[col_x], sub["MACE-SiO2_abs_dE_meV"],
            color=st.MODELS["sio2"]["color"], alpha=0.65, s=12, edgecolors="white", linewidths=0.3,
            label=rf"MACE-SiO$_2$ ($r={r_val:.2f},\ \rho={rho_val:.2f}$)",
        )
        ax.set_xlabel(xlab)
        ax.set_ylabel(r"$|\Delta E|$ (meV/atom)")
        ax.legend(fontsize=6.2)
        st.panel_label(ax, "ab"[idx])
    st.save(fig, str(FIGURES_DIR / "T_10_error_vs_pore_size_correlation"))
    plt.close(fig)
    print("Saved T_10_global_energy_distribution_mace_vs_dft, T_10_energy_density_distributions, T_10_error_vs_pore_size_correlation.{pdf,png}")


if __name__ == "__main__":
    main()
