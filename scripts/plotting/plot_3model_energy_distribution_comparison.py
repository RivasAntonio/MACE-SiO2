#!/usr/bin/env python3
"""
3-model compendium energy/volume benchmark plots using mace_sio2_style.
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

COMP_DIR = DATA_DIR / "T00_compendium_728"
MODELS = [("MACE-SiO2", "sio2"), ("MACE-m0", "mp0"), ("DeepMD", "dp")]
EXCLUDED = ["ANA", "ATS", "CFI", "ESV", "LOS"]
PRESSURE_ORDER = ["negat_00.40GPa", "negat_00.20GPa", "posit_00.00GPa", "posit_01.00GPa", "posit_01.50GPa"]
PRESSURE_MAP_GPA = {"negat_00.40GPa": -0.4, "negat_00.20GPa": -0.2, "posit_00.00GPa": 0.0, "posit_01.00GPa": 1.0, "posit_01.50GPa": 1.5}


def main():
    st.use()
    df_dft_raw = pd.read_csv(COMP_DIR / "dft_compendium_summary.tsv", sep="\t")
    dft_clean = df_dft_raw[~df_dft_raw["Topology"].isin(EXCLUDED)].copy()

    model_dfs = {}
    perf_summary, pressure_summary = [], []
    for raw_key, _ in MODELS:
        df_m = pd.read_csv(COMP_DIR / f"{raw_key}_compendium_summary.tsv", sep="\t")
        merged = pd.merge(dft_clean, df_m, on=["Pressure_Label", "Topology"], suffixes=("_dft", "_mlff"))
        offset_eV = float((merged["Energy_per_atom_eV_mlff"] - merged["Energy_per_atom_eV_dft"]).mean())
        merged["Energy_per_atom_eV_aligned"] = merged["Energy_per_atom_eV_mlff"] - offset_eV
        merged["dE_aligned_meV"] = (merged["Energy_per_atom_eV_aligned"] - merged["Energy_per_atom_eV_dft"]) * 1000.0
        merged["abs_dE_meV"] = merged["dE_aligned_meV"].abs()
        merged["dV_pct"] = ((merged["Volume_ang3_mlff"] - merged["Volume_ang3_dft"]) / merged["Volume_ang3_dft"]) * 100.0
        merged["abs_dV_pct"] = merged["dV_pct"].abs()
        merged["ED_dft"] = merged["Total_Energy_eV_dft"] / merged["Volume_ang3_dft"]
        merged["ED_mlff"] = (merged["Total_Energy_eV_mlff"] - offset_eV * merged["Num_Atoms_mlff"]) / merged["Volume_ang3_mlff"]
        merged["abs_dED"] = (merged["ED_mlff"] - merged["ED_dft"]).abs()
        model_dfs[raw_key] = merged

        r_val, _ = pearsonr(merged["Energy_per_atom_eV_dft"], merged["Energy_per_atom_eV_aligned"])
        rho_val, _ = spearmanr(merged["Energy_per_atom_eV_dft"], merged["Energy_per_atom_eV_aligned"])
        ss_tot = np.sum((merged["Energy_per_atom_eV_dft"] - merged["Energy_per_atom_eV_dft"].mean()) ** 2)
        ss_res = np.sum((merged["Energy_per_atom_eV_dft"] - merged["Energy_per_atom_eV_aligned"]) ** 2)
        perf_summary.append({
            "Model": raw_key, "N_structures": len(merged), "Offset_Shift_eV_atom": offset_eV,
            "Energy_MAE_meV": merged["abs_dE_meV"].mean(), "Energy_Median_meV": merged["abs_dE_meV"].median(),
            "Energy_RMSE_meV": np.sqrt(np.mean(merged["dE_aligned_meV"] ** 2)), "Energy_Max_meV": merged["abs_dE_meV"].max(),
            "Pearson_r": r_val, "Spearman_rho": rho_val, "R2": 1.0 - ss_res / ss_tot,
            "Volume_MAE_pct": merged["abs_dV_pct"].mean(), "Volume_Median_pct": merged["abs_dV_pct"].median(),
            "Volume_RMSE_pct": np.sqrt(np.mean(merged["dV_pct"] ** 2)), "Volume_Max_pct": merged["abs_dV_pct"].max(),
            "Energy_Density_MAE_eV_A3": merged["abs_dED"].mean(),
        })
        for p_lab in PRESSURE_ORDER:
            sub = merged[merged["Pressure_Label"] == p_lab]
            if not sub.empty:
                ss_tp = np.sum((sub["Energy_per_atom_eV_dft"] - sub["Energy_per_atom_eV_dft"].mean()) ** 2)
                ss_rp = np.sum((sub["Energy_per_atom_eV_dft"] - sub["Energy_per_atom_eV_aligned"]) ** 2)
                pressure_summary.append({
                    "Model": raw_key, "Pressure_Label": p_lab, "Pressure_GPa": PRESSURE_MAP_GPA[p_lab],
                    "N_structures": len(sub), "Energy_MAE_meV": sub["abs_dE_meV"].mean(),
                    "Energy_Median_meV": sub["abs_dE_meV"].median(), "Energy_RMSE_meV": np.sqrt(np.mean(sub["dE_aligned_meV"] ** 2)),
                    "R2": 1.0 - ss_rp / ss_tp, "Volume_MAE_pct": sub["abs_dV_pct"].mean(),
                    "Volume_Median_pct": sub["abs_dV_pct"].median(), "Volume_RMSE_pct": np.sqrt(np.mean(sub["dV_pct"] ** 2)),
                })

    df_perf = pd.DataFrame(perf_summary)
    df_press = pd.DataFrame(pressure_summary)
    df_perf.to_csv(COMP_DIR / "T10_3model_compendium_performance_comparison.tsv", sep="\t", index=False)
    df_press.to_csv(COMP_DIR / "T10_3model_by_pressure_comparison.tsv", sep="\t", index=False)

    # Figure 1: 1x3 Energy Parity
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.55))
    norm = mcolors.Normalize(vmin=0.0, vmax=15.0)
    cmap = plt.colormaps["RdYlGn_r"]
    sc = None
    for idx, (ax, (raw_key, st_key)) in enumerate(zip(axes, MODELS)):
        df_m = model_dfs[raw_key]
        x, y, err = df_m["Energy_per_atom_eV_dft"], df_m["Energy_per_atom_eV_aligned"], df_m["abs_dE_meV"]
        mn, mx = min(x.min(), y.min()) - 0.015, max(x.max(), y.max()) + 0.015
        ax.plot([mn, mx], [mn, mx], "k-", lw=0.9, zorder=2)
        ax.fill_between([mn, mx], [mn - 0.005, mx - 0.005], [mn + 0.005, mx + 0.005], color="0.5", alpha=0.15, zorder=1)
        sc = ax.scatter(x, y, c=err, cmap=cmap, norm=norm, s=12, edgecolors="black", linewidths=0.25, alpha=0.88, zorder=3)
        rm = df_perf[df_perf["Model"] == raw_key].iloc[0]
        disp = st.MODELS[st_key]["label"]
        ax.text(0.05, 0.95, f"{disp}\nMAE: {rm['Energy_MAE_meV']:.2f} meV/at\n$R^2$: {rm['R2']:.4f}", transform=ax.transAxes, va="top", fontsize=6.0)
        ax.set_xlabel("DFT $E$ (eV/atom)")
        ax.set_ylabel(f"{disp} $E$ (eV/atom)")
        ax.set_xlim(mn, mx)
        ax.set_ylim(mn, mx)
        ax.set_aspect("equal", "box")
        st.panel_label(ax, "abc"[idx])
    cbar = fig.colorbar(sc, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label(r"$|\Delta E|$ (meV/atom)")
    st.save(fig, str(FIGURES_DIR / "T10_3model_energy_distribution_comparison"))
    plt.close(fig)

    # Figure 2: 1x3 Volume Error Distribution
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.45))
    x_grid = np.linspace(-10, 15, 300)
    for idx, (ax, (raw_key, st_key)) in enumerate(zip(axes, MODELS)):
        dV = model_dfs[raw_key]["dV_pct"].dropna()
        col, disp = st.MODELS[st_key]["color"], st.MODELS[st_key]["label"]
        ax.hist(dV, bins=35, range=(-10, 15), color=col, alpha=0.7, edgecolor="white", lw=0.4, density=True, label=disp)
        ax.plot(x_grid, gaussian_kde(dV)(x_grid), color="black", lw=1.0)
        ax.axvline(0.0, color="black", ls="--", lw=0.8)
        rm = df_perf[df_perf["Model"] == raw_key].iloc[0]
        ax.text(0.05, 0.95, f"{disp}\nMAE: {rm['Volume_MAE_pct']:.2f}%\nMed: {rm['Volume_Median_pct']:.2f}%", transform=ax.transAxes, va="top", fontsize=6.0)
        ax.set_xlabel(r"$\Delta V / V_{\mathrm{DFT}}$ (%)")
        ax.set_ylabel("probability density" if idx == 0 else "")
        ax.set_xlim(-10, 15)
        st.panel_label(ax, "abc"[idx])
    st.save(fig, str(FIGURES_DIR / "T10_3model_volume_error_comparison"))
    plt.close(fig)

    # Figure 3: 1x2 Performance vs Pressure
    fig, axes = plt.subplots(1, 2, figsize=(st.W2, 2.6))
    for raw_key, st_key in [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]:
        sub_p = df_press[df_press["Model"] == raw_key].sort_values("Pressure_GPa")
        st.series(axes[0], sub_p["Pressure_GPa"], sub_p["Energy_MAE_meV"], st_key, line=True)
        st.series(axes[1], sub_p["Pressure_GPa"], sub_p["Volume_MAE_pct"], st_key, line=True)
    axes[0].set_ylabel("energy MAE (meV/atom)")
    axes[1].set_ylabel("volume MAE (%)")
    for idx, ax in enumerate(axes):
        ax.set_xlabel("pressure (GPa)")
        st.panel_label(ax, "ab"[idx])
    st.legend_top(fig, axes, ["sio2", "dp", "mp0"])
    st.save(fig, str(FIGURES_DIR / "T10_3model_by_pressure_grid"))
    plt.close(fig)
    print("Saved T10_3model_{energy_distribution_comparison,volume_error_comparison,by_pressure_grid}.{pdf,png}")


if __name__ == "__main__":
    main()
