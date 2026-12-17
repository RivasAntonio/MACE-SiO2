#!/usr/bin/env python3
"""
All-Silica Polymorphs & Zeolites: Energy vs Framework Density Benchmark (0 GPa)
using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

COMP_DIR = DATA_DIR / "T00_compendium_728"
T11_DIR = DATA_DIR / "T11_all_silica_FD"
EV_TO_KJMOL = 96.48533212
MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]
EXCLUDED = ["ANA", "ATS", "CFI", "ESV", "LOS"]


def load_and_filter_data() -> pd.DataFrame:
    df_dft_comp = pd.read_csv(COMP_DIR / "dft_compendium_summary.tsv", sep="\t")
    df_dft_extra = pd.read_csv(T11_DIR / "dense_and_zeo5_dft_summary.tsv", sep="\t")
    df_dft_0 = pd.concat(
        [df_dft_comp[df_dft_comp["Pressure_Label"] == "posit_00.00GPa"], df_dft_extra],
        ignore_index=True,
    )
    df_dft_0 = df_dft_0[~df_dft_0["Topology"].isin(EXCLUDED)].drop_duplicates(subset=["Topology"]).copy()
    df_dft_0["DFT_FD"] = (df_dft_0["Num_Atoms"] / 3.0) * 1000.0 / df_dft_0["Volume_ang3"]
    df_dft_0["DFT_E_Si_kJ_mol"] = df_dft_0["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL

    e_dft_qua = float(df_dft_0.loc[df_dft_0["Topology"] == "qua", "DFT_E_Si_kJ_mol"].iloc[0])
    e_dft_sod = float(df_dft_0.loc[df_dft_0["Topology"] == "SOD", "DFT_E_Si_kJ_mol"].iloc[0])
    df_dft_0["DFT_dE_quartz_kJ_mol"] = df_dft_0["DFT_E_Si_kJ_mol"] - e_dft_qua
    df_dft_0["DFT_dE_sod_kJ_mol"] = df_dft_0["DFT_E_Si_kJ_mol"] - e_dft_sod

    master = df_dft_0[["Topology", "Num_Atoms", "DFT_FD", "DFT_E_Si_kJ_mol", "DFT_dE_quartz_kJ_mol", "DFT_dE_sod_kJ_mol"]].copy()
    for raw_key, _ in MODELS:
        df_m_comp = pd.read_csv(COMP_DIR / f"{raw_key}_compendium_summary.tsv", sep="\t")
        df_z = pd.read_csv(T11_DIR / f"zeo5_summary_{raw_key}.tsv", sep="\t").rename(columns={"Structure": "Topology"})
        df_m_0 = pd.concat([df_m_comp[df_m_comp["Pressure_Label"] == "posit_00.00GPa"], df_z], ignore_index=True)
        df_m_0 = df_m_0[~df_m_0["Topology"].isin(EXCLUDED)].drop_duplicates(subset=["Topology"]).copy()
        df_m_0[f"{raw_key}_FD"] = (df_m_0["Num_Atoms"] / 3.0) * 1000.0 / df_m_0["Volume_ang3"]
        df_m_0[f"{raw_key}_E_Si_kJ_mol"] = df_m_0["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL
        e_q = float(df_m_0.loc[df_m_0["Topology"] == "qua", f"{raw_key}_E_Si_kJ_mol"].iloc[0])
        e_s = float(df_m_0.loc[df_m_0["Topology"] == "SOD", f"{raw_key}_E_Si_kJ_mol"].iloc[0])
        df_m_0[f"{raw_key}_dE_quartz_kJ_mol"] = df_m_0[f"{raw_key}_E_Si_kJ_mol"] - e_q
        df_m_0[f"{raw_key}_dE_sod_kJ_mol"] = df_m_0[f"{raw_key}_E_Si_kJ_mol"] - e_s
        master = pd.merge(
            master,
            df_m_0[["Topology", f"{raw_key}_FD", f"{raw_key}_E_Si_kJ_mol", f"{raw_key}_dE_quartz_kJ_mol", f"{raw_key}_dE_sod_kJ_mol"]],
            on="Topology",
            how="left",
        )

    for raw_key, _ in MODELS:
        shift = float((master[f"{raw_key}_E_Si_kJ_mol"] - master["DFT_E_Si_kJ_mol"]).mean())
        master[f"{raw_key}_E_T_aligned_kJ_mol"] = master[f"{raw_key}_E_Si_kJ_mol"] - shift
        master[f"{raw_key}_E_diff_kJ_mol"] = master[f"{raw_key}_E_Si_kJ_mol"] - master["DFT_E_Si_kJ_mol"]
        master[f"{raw_key}_abs_E_diff_kJ_mol"] = master[f"{raw_key}_E_diff_kJ_mol"].abs()
        master[f"{raw_key}_dE_diff_quartz_kJ_mol"] = master[f"{raw_key}_dE_quartz_kJ_mol"] - master["DFT_dE_quartz_kJ_mol"]
        master[f"{raw_key}_abs_dE_diff_quartz_kJ_mol"] = master[f"{raw_key}_dE_diff_quartz_kJ_mol"].abs()
        master[f"{raw_key}_dE_diff_sod_kJ_mol"] = master[f"{raw_key}_dE_sod_kJ_mol"] - master["DFT_dE_sod_kJ_mol"]
        master[f"{raw_key}_abs_dE_diff_sod_kJ_mol"] = master[f"{raw_key}_dE_diff_sod_kJ_mol"].abs()
        master[f"{raw_key}_FD_diff"] = master[f"{raw_key}_FD"] - master["DFT_FD"]

    master = master.sort_values("DFT_FD").reset_index(drop=True)
    master.to_csv(T11_DIR / "T11_all_silica_energy_vs_density_summary.tsv", sep="\t", index=False)
    return master


def plot_pair(master: pd.DataFrame, dft_col: str, m_suf: str, err_suf: str, ylab: str, ylim: tuple, stem_prefix: str):
    norm = mcolors.Normalize(vmin=0.0, vmax=5.0)
    cmap = plt.colormaps["RdYlGn_r"]
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    key_topos = ["ZEO-5", "qua", "coe", "cri", "tri", "MFI", "BEA", "CHA", "FAU", "RHO", "FER", "AFI", "LTA"]

    # 1. Combined
    fig, ax = plt.subplots(figsize=(st.W2 * 0.72, 3.2))
    ax.scatter(master["DFT_FD"], master[dft_col], facecolor="white", edgecolor="black", linewidths=0.7, s=18, marker="o", label=st.MODELS["dft"]["label"], zorder=2)
    for raw_key, st_key in MODELS:
        sub = master.dropna(subset=[f"{raw_key}_FD", f"{raw_key}{m_suf}"])
        ax.scatter(
            sub[f"{raw_key}_FD"], sub[f"{raw_key}{m_suf}"],
            c=cmap(norm(sub[f"{raw_key}{err_suf}"])), s=20, marker=st.MODELS[st_key]["marker"],
            edgecolors="black", linewidths=0.35, alpha=0.88, label=st.MODELS[st_key]["label"], zorder=3,
        )
    for topo in key_topos:
        sub = master[master["Topology"] == topo]
        if not sub.empty:
            dy = -9 if topo in ("qua", "tri", "FAU", "AFI") else 5
            ax.annotate(topo, (sub["DFT_FD"].values[0], sub[dft_col].values[0]), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=5.5, zorder=5)
    ax.set_xlabel(r"framework density (T / 1000 $\mathrm{\AA}^3$)")
    ax.set_ylabel(ylab)
    ax.set_xlim(9.5, 31.0)
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right", fontsize=6.0)
    fig.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, label=r"$|\Delta E|$ (kJ/mol Si)")
    st.save(fig, str(FIGURES_DIR / f"{stem_prefix}_combined"))
    plt.close(fig)

    # 2. 3-panel
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.6), sharey=True)
    for idx, (ax, (raw_key, st_key)) in enumerate(zip(axes, MODELS)):
        ax.scatter(master["DFT_FD"], master[dft_col], facecolor="white", edgecolor="black", linewidths=0.7, s=14, marker="o", label=st.MODELS["dft"]["label"] if idx == 0 else None, zorder=2)
        sub = master.dropna(subset=[f"{raw_key}_FD", f"{raw_key}{m_suf}"])
        ax.scatter(
            sub[f"{raw_key}_FD"], sub[f"{raw_key}{m_suf}"],
            c=cmap(norm(sub[f"{raw_key}{err_suf}"])), s=16, marker=st.MODELS[st_key]["marker"],
            edgecolors="black", linewidths=0.3, alpha=0.88, label=st.MODELS[st_key]["label"], zorder=3,
        )
        mae_e = float(sub[f"{raw_key}{err_suf}"].mean())
        mae_fd = float(np.abs(sub[f"{raw_key}_FD_diff"]).mean())
        disp = st.MODELS[st_key]["label"]
        ax.text(0.05, 0.94, f"{disp}\n$\\Delta E$ MAE: {mae_e:.2f} kJ/mol\nFD MAE: {mae_fd:.2f}", transform=ax.transAxes, va="top", fontsize=5.8)
        ax.set_xlabel(r"framework density (T / 1000 $\mathrm{\AA}^3$)")
        if idx == 0:
            ax.set_ylabel(ylab)
        ax.set_xlim(9.5, 31.0)
        ax.set_ylim(*ylim)
        st.panel_label(ax, "abc"[idx])
    fig.colorbar(sm, ax=axes, shrink=0.82, pad=0.02, label=r"$|\Delta E|$ (kJ/mol Si)")
    st.save(fig, str(FIGURES_DIR / f"{stem_prefix}_3panel"))
    plt.close(fig)


def main():
    st.use()
    master = load_and_filter_data()
    plot_pair(master, "DFT_E_Si_kJ_mol", "_E_T_aligned_kJ_mol", "_abs_dE_diff_quartz_kJ_mol", r"total energy $E_{\mathrm{T}}$ (kJ/mol Si)", (-2835.0, -2790.0), "T11_all_silica_total_energy_vs_density")
    plot_pair(master, "DFT_dE_quartz_kJ_mol", "_dE_quartz_kJ_mol", "_abs_dE_diff_quartz_kJ_mol", r"$\Delta E$ vs. $\alpha$-quartz (kJ/mol Si)", (-2.0, 42.0), "T11_all_silica_energy_vs_density")
    plot_pair(master, "DFT_dE_sod_kJ_mol", "_dE_sod_kJ_mol", "_abs_dE_diff_sod_kJ_mol", r"$\Delta E$ vs. SOD (kJ/mol Si)", (-18.0, 26.0), "T11_all_silica_energy_vs_density_sod")
    print("Saved all 6 T11_all_silica_*_vs_density_{combined,3panel}.{pdf,png}")


if __name__ == "__main__":
    main()
