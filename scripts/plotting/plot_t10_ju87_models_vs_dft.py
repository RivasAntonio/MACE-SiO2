#!/usr/bin/env python3
"""
Plot Test 10 JU-87 (18MR/3MR zeolite) 4-panel models vs DFT benchmark
using mace_sio2_style.

Note: JU-87 reference DFT relaxations were run at ENCUT = 500 eV (negligible
Pulay stress), so DFT points are plotted at their nominal pressures.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

MLFF_MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def main():
    st.use()
    ju_dir = DATA_DIR / "T10_JU87"
    df_cmp = pd.read_csv(ju_dir / "ju87_models_vs_dft_comparison.tsv", sep="\t")
    df_cell = pd.read_csv(ju_dir / "ju87_cell_parameters_nlc_comparison.csv")

    with plt.rc_context({
        "font.size": 10,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 6.5,
        "figure.constrained_layout.use": False,
    }):
        fig = plt.figure(figsize=(st.W2, 5.4))
        gs = fig.add_gridspec(
            1, 2,
            left=0.115, right=0.985, bottom=0.095, top=0.895,
            wspace=0.30,
        )
        gs_left = gs[0, 0].subgridspec(2, 1, height_ratios=[0.65, 0.35], hspace=0.20)
        gs_a = gs_left[0, 0].subgridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.10)
        ax_a_top = fig.add_subplot(gs_a[0, 0])
        ax_a_bot = fig.add_subplot(gs_a[1, 0], sharex=ax_a_top)
        ax_c = fig.add_subplot(gs_left[1, 0], sharex=ax_a_bot)

        gs_right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.22)
        ax_b = fig.add_subplot(gs_right[0, 0])
        ax_d = fig.add_subplot(gs_right[1, 0], sharex=ax_b)

        dft_c = df_cell[df_cell["Model"] == "DFT"].sort_values("Pressure_GPa")

        # --- Panel (a) top: c(P)/c0 ---
        ax_a_top.axhline(1.0, color="0.45", ls=":", lw=0.9, zorder=1)
        st.series(ax_a_top, dft_c["Pressure_GPa"], dft_c["c_c0_ratio_neg04"], "dft", line=True, markeredgewidth=0.95)
        for raw_key, st_key in MLFF_MODELS:
            sub = df_cell[df_cell["Model"] == raw_key].sort_values("Pressure_GPa")
            st.series(ax_a_top, sub["Pressure_GPa"], sub["c_c0_ratio_neg04"], st_key, line=True, markeredgewidth=0.95)
        ax_a_top.tick_params(labelbottom=False)
        ax_a_top.set_ylim(0.9973, 1.0072)
        ax_a_top.set_yticks([0.998, 1.000, 1.002, 1.004, 1.006])
        ax_a_top.set_ylabel(r"$c/c_0$")

        # --- Panel (a) bottom: a(P)/a0 and b(P)/b0 ---
        ax_a_bot.axhline(1.0, color="0.45", ls=":", lw=0.9, zorder=1)
        st.series(ax_a_bot, dft_c["Pressure_GPa"], dft_c["a_a0_ratio_neg04"], "dft", line=True, markeredgewidth=0.95)
        for raw_key, st_key in MLFF_MODELS:
            sub = df_cell[df_cell["Model"] == raw_key].sort_values("Pressure_GPa")
            col = st.MODELS[st_key]["color"]
            st.series(ax_a_bot, sub["Pressure_GPa"], sub["a_a0_ratio_neg04"], st_key, line=True, markeredgewidth=0.95)
            ax_a_bot.plot(
                sub["Pressure_GPa"], sub["b_b0_ratio_neg04"], "--",
                color=col, marker=st.MODELS[st_key]["marker"], markerfacecolor="white",
                markeredgecolor=col, markeredgewidth=1.0, markersize=5.8, zorder=3,
            )

        h_filled = plt.Line2D([], [], linestyle="-", color="0.25", marker="o",
                              markerfacecolor="0.25", markeredgecolor="white", markeredgewidth=0.95,
                              markersize=5.8, label="filled $a$")
        h_unfilled = plt.Line2D([], [], linestyle="--", color="0.25", marker="o",
                                markerfacecolor="white", markeredgecolor="0.25", markeredgewidth=1.0,
                                markersize=5.5, label="unfilled $b$")
        ax_a_bot.legend(handles=[h_filled, h_unfilled], loc="lower left", fontsize=8.0,
                        labelspacing=0.2, handlelength=1.6, handletextpad=0.35, borderaxespad=0.3)
        ax_a_bot.tick_params(labelbottom=False)
        ax_a_bot.set_ylim(0.930, 1.010)
        ax_a_bot.set_yticks([0.94, 0.96, 0.98, 1.00])
        ax_a_bot.set_ylabel(r"$a/a_0,\,b/b_0$")

        # --- Panel (b): Relative Unit-Cell Volume V(P)/V0 ---
        ax_b.axhline(1.0, color="0.45", ls=":", lw=0.9, zorder=1)
        st.series(ax_b, dft_c["Pressure_GPa"], dft_c["V_V0_ratio_neg04"], "dft", line=True, markeredgewidth=0.95)
        for raw_key, st_key in MLFF_MODELS:
            sub = df_cell[df_cell["Model"] == raw_key].sort_values("Pressure_GPa")
            st.series(ax_b, sub["Pressure_GPa"], sub["V_V0_ratio_neg04"], st_key, line=True, markeredgewidth=0.95)
        ax_b.tick_params(labelbottom=False)
        ax_b.set_ylabel(r"$V(P)/V_0$")

        # --- Panel (c): Absolute Strain-Energy Error vs DFT ---
        ax_c.axhline(0.0, color="0.45", ls=":", lw=0.9, zorder=1)
        for raw_key, st_key in MLFF_MODELS:
            sub = df_cmp[df_cmp["Model"] == raw_key].sort_values("Pressure_GPa")
            st.series(ax_c, sub["Pressure_GPa"], sub["abs_Delta_E_strain_meV"], st_key, line=True, markeredgewidth=0.95)
        ax_c.set_yticks([0.0, 1.0, 2.0])
        ax_c.set_xlabel("pressure (GPa)")
        ax_c.set_ylabel(r"$|\Delta E - \Delta E_{\mathrm{DFT}}|$ (meV/atom)")

        # --- Panel (d): Mean 3MR Geometric Altitude h_3MR ---
        sub_dft = df_cmp[df_cmp["Model"] == "MACE-SiO2"].sort_values("Pressure_GPa")
        st.series(ax_d, sub_dft["Pressure_GPa"], sub_dft["Altitude_3MR_DFT_ang"], "dft", line=True, markeredgewidth=0.95)
        for raw_key, st_key in MLFF_MODELS:
            sub = df_cmp[df_cmp["Model"] == raw_key].sort_values("Pressure_GPa")
            st.series(ax_d, sub["Pressure_GPa"], sub["Altitude_3MR_ML_ang"], st_key, line=True, markeredgewidth=0.95)
        ax_d.set_xlabel("pressure (GPa)")
        ax_d.set_ylabel(r"3MR altitude $h_{\mathrm{3MR}}$ ($\mathrm{\AA}$)")

        # Shared top legend
        models_leg = ["dft", "sio2", "dp", "mp0"]
        handles = [
            plt.Line2D([], [], linestyle="-", **st.style(m, markersize=6.5, markeredgewidth=0.95))
            for m in models_leg
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
            ncol=4, fontsize=9.0, frameon=False, handletextpad=0.4, columnspacing=1.1,
        )

        # Panel labels a, b, c, d
        ax_a_top.text(-0.22, 1.05, "a", transform=ax_a_top.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax_b.text(-0.20, 1.025, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax_c.text(-0.22, 1.03, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax_d.text(-0.20, 1.025, "d", transform=ax_d.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")

        st.save(fig, str(FIGURES_DIR / "T_10_JU87_3MR_models_vs_dft"))
        plt.close(fig)
        print("Saved T_10_JU87_3MR_models_vs_dft.{pdf,png}")


if __name__ == "__main__":
    main()
