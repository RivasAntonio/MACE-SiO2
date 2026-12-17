#!/usr/bin/env python3
"""
Generate Multi-Pressure Energy vs. Framework Density Publication Figures
using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

COMP_DIR = DATA_DIR / "T00_compendium_728"
T11_DIR = DATA_DIR / "T11_all_silica_FD"
EV_TO_KJMOL = 96.48533212
NON_ZERO_PRESSURES = [
    ("negat_00.40GPa", -0.4, r"$-0.40$ GPa"),
    ("negat_00.20GPa", -0.2, r"$-0.20$ GPa"),
    ("posit_01.00GPa", 1.0, r"$+1.00$ GPa"),
    ("posit_01.50GPa", 1.5, r"$+1.50$ GPa"),
]
MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def load_harmonized_by_pressure_data() -> pd.DataFrame:
    df_dft_all = pd.read_csv(COMP_DIR / "dft_compendium_summary.tsv", sep="\t")
    df_perf = pd.read_csv(COMP_DIR / "T10_3model_compendium_performance_comparison.tsv", sep="\t")
    offset_map = dict(zip(df_perf["Model"], df_perf["Offset_Shift_eV_atom"]))
    excluded = ["ANA", "ATS", "CFI", "ESV", "LOS"]
    model_dfs = {rk: pd.read_csv(COMP_DIR / f"{rk}_compendium_summary.tsv", sep="\t") for rk, _ in MODELS}

    chunks = []
    for p_label, p_val, _ in NON_ZERO_PRESSURES:
        sub_d = df_dft_all[(df_dft_all["Pressure_Label"] == p_label) & (~df_dft_all["Topology"].isin(excluded))].copy()
        sub_d["DFT_FD"] = (sub_d["Num_Atoms"] / 3.0) * 1000.0 / sub_d["Volume_ang3"]
        sub_d["DFT_E_Si_kJ_mol"] = sub_d["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL
        sub_d = sub_d.rename(columns={"Energy_per_atom_eV": "DFT_Energy_per_atom_eV"})
        merged = sub_d[["Topology", "Num_Atoms", "Pressure_Label", "DFT_FD", "DFT_E_Si_kJ_mol", "DFT_Energy_per_atom_eV"]].copy()
        for raw_key, _ in MODELS:
            sub_m = model_dfs[raw_key][model_dfs[raw_key]["Pressure_Label"] == p_label].copy()
            sub_m[f"{raw_key}_FD"] = (sub_m["Num_Atoms"] / 3.0) * 1000.0 / sub_m["Volume_ang3"]
            sub_m[f"{raw_key}_E_Si_kJ_mol"] = sub_m["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL
            sub_m[f"{raw_key}_Energy_aligned_eV"] = sub_m["Energy_per_atom_eV"] - offset_map[raw_key]
            merged = pd.merge(merged, sub_m[["Topology", f"{raw_key}_FD", f"{raw_key}_E_Si_kJ_mol", f"{raw_key}_Energy_aligned_eV"]], on="Topology", how="inner")
            merged[f"{raw_key}_abs_err_meV_at"] = (merged[f"{raw_key}_Energy_aligned_eV"] - merged["DFT_Energy_per_atom_eV"]).abs() * 1000.0
            merged[f"{raw_key}_abs_err_kJ_mol"] = merged[f"{raw_key}_abs_err_meV_at"] * 3.0 * EV_TO_KJMOL / 1000.0
        merged["Pressure_GPa"] = p_val
        chunks.append(merged)

    df_all = pd.concat(chunks, ignore_index=True)
    df_all.to_csv(T11_DIR / "T11_all_silica_energy_vs_density_by_pressure_summary.tsv", sep="\t", index=False)
    return df_all


def main():
    st.use()
    df_all = load_harmonized_by_pressure_data()
    norm = mcolors.Normalize(vmin=0.0, vmax=5.0)
    cmap = plt.colormaps["RdYlGn_r"]
    key_topos = ["FAU", "LTA", "CHA", "MFI", "BEA", "FER", "RHO", "AFI", "MEL", "AST"]

    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.9))
    for idx, (ax, (p_label, _, p_tex)) in enumerate(zip(axes.flat, NON_ZERO_PRESSURES)):
        sub_p = df_all[df_all["Pressure_Label"] == p_label]
        ax.scatter(sub_p["DFT_FD"], sub_p["DFT_E_Si_kJ_mol"], facecolor="white", edgecolor="black", linewidths=0.7, s=16, marker="o", zorder=2, label=st.MODELS["dft"]["label"] if idx == 0 else None)
        for raw_key, st_key in MODELS:
            colors = cmap(norm(sub_p[f"{raw_key}_abs_err_kJ_mol"]))
            ax.scatter(
                sub_p[f"{raw_key}_FD"], sub_p[f"{raw_key}_E_Si_kJ_mol"],
                c=colors, s=18, marker=st.MODELS[st_key]["marker"], edgecolors="black", linewidths=0.35, alpha=0.88, zorder=3,
                label=st.MODELS[st_key]["label"] if idx == 0 else None,
            )
        for topo in key_topos:
            tr = sub_p[sub_p["Topology"] == topo]
            if not tr.empty:
                ax.annotate(topo, (tr["DFT_FD"].values[0], tr["DFT_E_Si_kJ_mol"].values[0]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=5.2, zorder=5)

        mae_ft = sub_p["MACE-SiO2_abs_err_meV_at"].mean()
        mae_dp = sub_p["DeepMD_abs_err_meV_at"].mean()
        mae_m0 = sub_p["MACE-m0_abs_err_meV_at"].mean()
        ax.text(0.04, 0.95, f"$P={p_tex}$ ($N={len(sub_p)}$)\nMAE (meV/at): {mae_ft:.2f} / {mae_dp:.2f} / {mae_m0:.2f}", transform=ax.transAxes, va="top", fontsize=5.8)
        ax.set_xlabel(r"framework density (T / 1000 $\mathrm{\AA}^3$)")
        ax.set_ylabel(r"energy per T site (kJ/mol Si)")
        ax.set_xlim(11.5, 27.5)
        ax.set_ylim(sub_p["DFT_E_Si_kJ_mol"].min() - 8.0, sub_p["DFT_E_Si_kJ_mol"].max() + 15.0)
        st.panel_label(ax, "abcd"[idx])

    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=4, frameon=False, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes, orientation="horizontal", shrink=0.6, pad=0.04, label=r"$|E_{\mathrm{model}} - E_{\mathrm{DFT}}|$ (kJ/mol Si)")
    st.save(fig, str(FIGURES_DIR / "T11_all_silica_energy_vs_density_multi_pressure_grid"))
    plt.close(fig)

    for p_label, _, _ in NON_ZERO_PRESSURES:
        fig, ax = plt.subplots(figsize=(st.W1, 2.7))
        sub_p = df_all[df_all["Pressure_Label"] == p_label]
        ax.scatter(sub_p["DFT_FD"], sub_p["DFT_E_Si_kJ_mol"], facecolor="white", edgecolor="black", linewidths=0.7, s=16, marker="o", label=st.MODELS["dft"]["label"], zorder=2)
        for raw_key, st_key in MODELS:
            colors = cmap(norm(sub_p[f"{raw_key}_abs_err_kJ_mol"]))
            ax.scatter(sub_p[f"{raw_key}_FD"], sub_p[f"{raw_key}_E_Si_kJ_mol"], c=colors, s=18, marker=st.MODELS[st_key]["marker"], edgecolors="black", linewidths=0.35, alpha=0.88, label=st.MODELS[st_key]["label"], zorder=3)
        ax.set_xlabel(r"framework density (T / 1000 $\mathrm{\AA}^3$)")
        ax.set_ylabel(r"energy per T site (kJ/mol Si)")
        ax.set_xlim(11.5, 27.5)
        ax.set_ylim(sub_p["DFT_E_Si_kJ_mol"].min() - 8.0, sub_p["DFT_E_Si_kJ_mol"].max() + 15.0)
        ax.legend(loc="upper right", fontsize=5.8)
        fig.colorbar(sm, ax=ax, shrink=0.85, pad=0.03, label=r"$|\Delta E|$ (kJ/mol Si)")
        p_clean = p_label.replace("negat_", "neg_").replace("posit_", "pos_")
        st.save(fig, str(FIGURES_DIR / f"T11_all_silica_energy_vs_density_{p_clean}"))
        plt.close(fig)
    print("Saved T11 multi-pressure energy vs density figures.{pdf,png}")


if __name__ == "__main__":
    main()
