#!/usr/bin/env python3
"""
Generate AFI (AlPO4-5 / SSZ-24) Manuscript and SI Figures using mace_sio2_style:
  1. T08_T12_AFI_main_results.{pdf,png}: 3-panel composite (EOS, symmetry breaking, 300 K MD angles)
  2. T12_AFI_MD_angle_distribution_comparison.{pdf,png}: 3-phase MD angle distribution
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

AFI_DATA = DATA_DIR / "T08_T12_AFI"
MLFF_MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def plot_main_text_figure():
    df_exp = pd.read_csv(AFI_DATA / "T08_experimental_AFI_compression.tsv", sep="\t").dropna(subset=["Pressure_GPa"])
    v0_exp = df_exp.loc[df_exp["Pressure_GPa"] == 0.0, "V_ang3"].iloc[0]
    df_exp["V_over_V0"] = df_exp["V_ang3"] / v0_exp

    df_dft = pd.read_csv(AFI_DATA / "dft_afi_r2scan_pressure_summary.tsv", sep="\t")
    v0_dft = df_dft.loc[df_dft["Pressure_GPa"] == 0.0, "Volume_unit_A3"].iloc[0]
    df_dft["V_over_V0"] = df_dft["Volume_unit_A3"] / v0_dft
    df_dft["P_plot"] = st.dft_converged_pressure(df_dft["Pressure_GPa"], st.framework_density(24, df_dft["Volume_unit_A3"]))
    df_dft = df_dft.sort_values("P_plot")

    # Compute lowest-energy state per pressure from AFI_fire_rfo_summary_{model}.tsv
    lowest_frames = []
    for raw_key, _ in MLFF_MODELS:
        df_m = pd.read_csv(AFI_DATA / f"AFI_fire_rfo_summary_{raw_key}.tsv", sep="\t")
        df_m["Model"] = raw_key
        for p in sorted(df_m["Pressure_GPa"].unique()):
            sub_p = df_m[df_m["Pressure_GPa"] == p]
            lowest_frames.append(sub_p.loc[sub_p["Energy_eV"].idxmin()].copy())
    df_lowest = pd.DataFrame(lowest_frames)
    angles_data = np.load(AFI_DATA / "all_methods_angles.npz", allow_pickle=True)["all_angles"].item()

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
    }):
        fig = plt.figure(figsize=(st.W2, 4.7))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], hspace=0.1, wspace=0.08)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
        ax_c = fig.add_subplot(gs[:, 1])

        # (a) Equation of State V(P)/V0
        ax = ax_a
        ax.plot(
            df_exp["Pressure_GPa"], df_exp["V_over_V0"], "s",
            color="#444444", markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=1.0,
            markersize=6.0, label="Exp. (XRD)", zorder=6,
        )
        st.series(ax, df_dft["P_plot"], df_dft["V_over_V0"], "dft", line=False, markeredgewidth=0.95)

        for raw_key, st_key in MLFF_MODELS:
            sub = df_lowest[df_lowest["Model"] == raw_key].sort_values("Pressure_GPa")
            v0_m = sub.loc[sub["Pressure_GPa"] == 0.0, "Volume_ang3"].iloc[0]
            st.series(ax, sub["Pressure_GPa"], sub["Volume_ang3"] / v0_m, st_key, line=True, markeredgewidth=0.95)

        sym_file = AFI_DATA / "AFI_bfgs_rfo_summary_MACE-SiO2_fix_sym.tsv"
        if sym_file.exists():
            sub_sym = pd.read_csv(sym_file, sep="\t")
            sub_sym = sub_sym[sub_sym["Direction"] == "compression"].sort_values("Pressure_GPa")
            v0_sym = sub_sym.loc[sub_sym["Pressure_GPa"] == 0.0, "Volume_ang3"].iloc[0]
            ax.plot(
                sub_sym["Pressure_GPa"], sub_sym["Volume_ang3"] / v0_sym, "--",
                color=st.MODELS["sio2"]["color"], marker="o", markerfacecolor="white",
                markeredgecolor=st.MODELS["sio2"]["color"], markeredgewidth=1.0, markersize=5.8,
                label=r"MACE-SiO$_2$ ($P6/mcc$)", zorder=3,
            )

        ax.tick_params(labelbottom=False)
        ax.set_ylabel(r"$V(P)/V_0$")
        ax.set_ylim(0.765, 1.015)
        ax.legend(fontsize=8.2, loc="lower left", labelspacing=0.25, handlelength=1.6, handletextpad=0.35, borderaxespad=0.35)

        # (b) Lattice parameters a(P) and b(P)
        ax = ax_b
        h_exp, = ax.plot(
            df_exp["Pressure_GPa"], df_exp["a_ang"], "s",
            color="#444444", markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=1.0,
            markersize=6.0, label="Exp. $a$", zorder=6,
        )
        h_dft, = st.series(ax, df_dft["P_plot"], df_dft["a_unit"], "dft", line=False, label=r"DFT $a=b$", markeredgewidth=0.95)

        for raw_key, st_key in MLFF_MODELS:
            sub = df_lowest[df_lowest["Model"] == raw_key].sort_values("Pressure_GPa")
            col = st.MODELS[st_key]["color"]
            st.series(ax, sub["Pressure_GPa"], sub["a_ang"], st_key, line=True, label="_nolegend_", markeredgewidth=0.95)
            ax.plot(
                sub["Pressure_GPa"], sub["b_ang"], "--",
                color=col, marker=st.MODELS[st_key]["marker"], markerfacecolor="white",
                markeredgecolor=col, markeredgewidth=1.0, markersize=5.8, label="_nolegend_", zorder=3,
            )

        h_filled = plt.Line2D([], [], linestyle="-", color="0.25", marker="o",
                              markerfacecolor="0.25", markeredgecolor="white", markeredgewidth=0.95,
                              markersize=6.0, label="$a$")
        h_unfilled = plt.Line2D([], [], linestyle="--", color="0.25", marker="o",
                                markerfacecolor="white", markeredgecolor="0.25", markeredgewidth=1.0,
                                markersize=5.8, label="$b$")

        ax.set_xlabel("pressure (GPa)")
        ax.set_ylabel(r"$a, b$ ($\mathrm{\AA}$)")
        ax.set_ylim(12.22, 13.94)
        ax.legend(
            handles=[h_exp, h_dft, h_filled, h_unfilled],
            ncol=1, fontsize=8.2, loc="lower left",
            labelspacing=0.25, handlelength=1.8, handletextpad=0.35, borderaxespad=0.35,
        )

        # (c) 300 K MD Si-O-Si Angle Distribution
        ax = ax_c
        theta_grid = np.linspace(130, 185, 400)
        ax.axvline(149.2, color="black", ls="--", lw=1.3, label=r"Exp. ($149.2^\circ$)", zorder=7)

        md_series = [
            ("MACE-FT", "sio2", None),
            ("DeepMD", "dp", None),
            ("MACE-PBE", "mp0", None),
            ("MACE-r2SCAN", "matpes", None),
            ("SLC-FF", None, ("#7f7f7f", "SLC-FF")),
        ]
        max_pdf = 0.0
        for key_m, st_key, custom in md_series:
            if key_m not in angles_data:
                continue
            ang = np.asarray(angles_data[key_m]["prod"]).flatten()
            pdf = gaussian_kde(ang)(theta_grid)
            max_pdf = max(max_pdf, float(pdf.max()))
            if st_key is not None:
                col = st.MODELS[st_key]["color"]
                lbl = st.MODELS[st_key]["label"]
            else:
                col, lbl = custom
            ax.plot(theta_grid, pdf, "-", color=col, lw=1.6, label=lbl, zorder=5 if st_key == "sio2" else 4)
            if st_key == "sio2":
                ax.fill_between(theta_grid, 0, pdf, color=col, alpha=0.15, zorder=2)

        ax.set_xlabel(r"$\theta_{\mathrm{Si-O-Si}}$ ($^\circ$)")
        ax.set_ylabel("probability density")
        ax.set_xlim(132, 183)
        ax.set_ylim(0.0, max_pdf * 1.50)
        ax.legend(fontsize=8.5, loc="upper right", labelspacing=0.30, handlelength=1.6, handletextpad=0.4)

        ax_a.text(-0.18, 1.02, "a", transform=ax_a.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax_b.text(-0.18, 1.02, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax_c.text(-0.16, 1.01, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")

        st.save(fig, str(FIGURES_DIR / "T08_T12_AFI_main_results"))
        plt.close(fig)


def plot_si_md_comparison():
    angles_data = np.load(AFI_DATA / "all_methods_angles.npz", allow_pickle=True)["all_angles"].item()
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.55), sharey=False)
    phases = ["opt", "equil", "prod"]

    md_series = [
        ("MACE-FT", st.MODELS["sio2"]["label"], st.MODELS["sio2"]["color"]),
        ("DeepMD", st.MODELS["dp"]["label"], st.MODELS["dp"]["color"]),
        ("MACE-PBE", st.MODELS["mp0"]["label"], st.MODELS["mp0"]["color"]),
        ("MACE-r2SCAN", st.MODELS["matpes"]["label"], st.MODELS["matpes"]["color"]),
        ("SLC-FF", "SLC-FF", "#7f7f7f"),
    ]
    theta_grid = np.linspace(130, 185, 400)

    for idx, phase_key in enumerate(phases):
        ax = axes[idx]
        ax.axvline(180.0, color="0.55", ls=":", lw=1.0, label=r"$P6/mcc$ ($180^\circ$)")
        ax.axvline(152.7, color="black", ls="--", lw=1.0, label=r"Exp. ($152.7^\circ$)", zorder=7)

        max_pdf = 0.0
        for key_m, label_m, col in md_series:
            if key_m not in angles_data:
                continue
            arr = np.asarray(angles_data[key_m][phase_key]).flatten()
            pdf = gaussian_kde(arr)(theta_grid)
            max_pdf = max(max_pdf, float(pdf.max()))
            ax.plot(theta_grid, pdf, color=col, lw=1.2, label=f"{label_m} (${arr.mean():.1f}^\\circ$)")
            if key_m == "MACE-FT":
                ax.fill_between(theta_grid, 0, pdf, color=col, alpha=0.14)

        ax.set_xlabel(r"$\theta_{\mathrm{Si-O-Si}}$ ($^\circ$)")
        ax.set_ylabel("probability density")
        ax.set_xlim(132, 183)
        ax.set_ylim(0.0, max_pdf * 1.50)
        ax.legend(fontsize=5.3, loc="upper right")
        st.panel_label(ax, "abc"[idx])

    st.save(fig, str(FIGURES_DIR / "T12_AFI_MD_angle_distribution_comparison"))
    plt.close(fig)


if __name__ == "__main__":
    st.use()
    plot_main_text_figure()
    plot_si_md_comparison()
    print("Saved T08_T12_AFI_main_results.{pdf,png} and T12_AFI_MD_angle_distribution_comparison.{pdf,png}")
