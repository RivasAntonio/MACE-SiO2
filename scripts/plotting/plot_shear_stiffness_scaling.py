#!/usr/bin/env python3
"""
Plot shear stiffness scaling (SP vs MIN) across high-symmetry IZA frameworks
using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

SYS_COLORS = {"hexagonal": "#1f77b4", "tetragonal": "#ff7f0e", "trigonal": "#2ca02c"}
SYS_MARKERS = {"hexagonal": "o", "tetragonal": "s", "trigonal": "^"}


def main():
    st.use_esi()
    df = pd.read_csv(DATA_DIR / "shear_S21" / "prove_sp_vs_min_master_comparison.tsv", sep="\t")
    df = df[df["Fitted_Both"] == True].copy()
    df["sys_key"] = df["System"].str.lower()

    fig, axes = plt.subplots(1, 2, figsize=(st.W_ESI, 2.9))

    # (a) k_MIN vs k_SP
    ax = axes[0]
    k_max = max(df["k_sp_meV_atom_A2"].max(), df["k_meV_atom_A2"].max()) * 1.05
    grid = np.linspace(0, k_max, 100)
    ax.plot(grid, grid, "k--", lw=0.9, label=r"$1:1$ ($k_{\min} = k_{\mathrm{SP}}$)")
    ax.plot(grid, grid / 3.0, color="0.45", ls=":", lw=0.9, label=r"$k_{\mathrm{SP}}/3$")

    for sys_name in ["hexagonal", "tetragonal", "trigonal"]:
        sub = df[df["sys_key"] == sys_name]
        ax.scatter(
            sub["k_sp_meV_atom_A2"], sub["k_meV_atom_A2"],
            color=SYS_COLORS[sys_name], marker=SYS_MARKERS[sys_name],
            edgecolors="white", linewidths=0.5, s=24, alpha=0.85,
            label=f"{sys_name.capitalize()} ($N={len(sub)}$)",
        )
    ax.set_xlabel(r"$k_{\mathrm{SP}}$ (meV atom$^{-1}$ $\mathrm{\AA}^{-2}$)")
    ax.set_ylabel(r"$k_{\min}$ (meV atom$^{-1}$ $\mathrm{\AA}^{-2}$)")
    ax.legend(fontsize=6.0, loc="upper left")
    st.panel_label(ax, "a")

    # (b) Softening Ratio distribution
    ax2 = axes[1]
    data_box = [df[df["sys_key"] == s]["Softening_Ratio"].dropna().values for s in ["hexagonal", "tetragonal", "trigonal"]]
    bp = ax2.boxplot(data_box, tick_labels=["Hexagonal", "Tetragonal", "Trigonal"], patch_artist=True)
    for patch, s in zip(bp["boxes"], ["hexagonal", "tetragonal", "trigonal"]):
        patch.set_facecolor(SYS_COLORS[s])
        patch.set_alpha(0.65)
        patch.set_linewidth(0.7)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.0)
    ax2.set_ylabel(r"softening ratio ($k_{\min} / k_{\mathrm{SP}}$)")
    st.panel_label(ax2, "b")

    st.save(fig, str(FIGURES_DIR / "prove_sp_vs_min_stiffness_scaling"))
    plt.close(fig)
    print("Saved prove_sp_vs_min_stiffness_scaling.{pdf,png}")


if __name__ == "__main__":
    main()
