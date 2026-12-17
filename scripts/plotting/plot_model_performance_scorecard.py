#!/usr/bin/env python3
"""
Publication Figure & Table: Model Performance Scorecard for Energy and Volume Fitting
across 728 structures using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

COMP_DIR = DATA_DIR / "T00_compendium_728"
ORDER_MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def load_data():
    df_comp = pd.read_csv(COMP_DIR / "T10_3model_compendium_performance_comparison.tsv", sep="\t")
    df_p = pd.read_csv(COMP_DIR / "T10_3model_by_pressure_comparison.tsv", sep="\t")
    df_geom = pd.read_csv(COMP_DIR / "T10_3model_geometry_and_rings_summary.tsv", sep="\t")
    return df_comp, df_p, df_geom


def generate_latex_table(df_comp):
    rows_tex = []
    for raw_key, st_key in ORDER_MODELS:
        r = df_comp[df_comp["Model"] == raw_key].iloc[0]
        disp = r"\textbf{MACE-SiO$_2$}" if raw_key == "MACE-SiO2" else st.MODELS[st_key]["label"]
        rows_tex.append(
            f"    {disp:22s} & {r['Energy_MAE_meV']:.2f} & {r['Energy_Median_meV']:.2f} & "
            f"{r['Energy_RMSE_meV']:.2f} & {r['R2']:.4f} & "
            f"{r['Volume_MAE_pct']:.2f} & {r['Volume_Median_pct']:.2f} \\\\"
        )
    latex_table = (
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Global Energy and Unit-Cell Volume Fitting Performance across the 728-Structure Pure-Silica Zeolite Compendium}\n"
        "\\label{tab:scorecard_performance}\n"
        "\\begin{tabular}{lcccccc}\n\\hline\\hline\n"
        "\\textbf{Model} & \\textbf{E MAE} & \\textbf{E Med.} & \\textbf{E RMSE} & \\textbf{$R^2$} & \\textbf{V MAE} & \\textbf{V Med.} \\\\\n"
        " & (meV/at) & (meV/at) & (meV/at) & & (\\%) & (\\%) \\\\\n\\hline\n"
        + "\n".join(rows_tex)
        + "\n\\hline\\hline\n\\end{tabular}\n\\end{table}\n"
    )
    (COMP_DIR / "scorecard_performance_table.tex").write_text(latex_table)


def plot_scorecard_figure(df_comp, df_p, df_geom):
    fig, axes = plt.subplots(2, 3, figsize=(st.W2, 4.8))
    x_pos = np.arange(len(ORDER_MODELS))
    width = 0.36
    xtick_labels = [st.MODELS[sk]["label"] for _, sk in ORDER_MODELS]

    # (a) Energy Error (MAE & RMSE)
    ax_a = axes[0, 0]
    for i, (raw_key, st_key) in enumerate(ORDER_MODELS):
        col = st.MODELS[st_key]["color"]
        r = df_comp[df_comp["Model"] == raw_key].iloc[0]
        for j, (val, hatch) in enumerate([(r["Energy_MAE_meV"], None), (r["Energy_RMSE_meV"], "////")]):
            x0 = i + (j - 0.5) * width
            ax_a.bar(x0, val, width * 0.92, color=col if hatch is None else "white", edgecolor=col, hatch=hatch, lw=0.8)
            ax_a.text(x0, val + 0.15, f"{val:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(xtick_labels, fontsize=6.5)
    ax_a.set_ylabel("energy error (meV/atom)")
    ax_a.set_ylim(0, 8.6)
    ax_a.legend(
        handles=[Patch(facecolor="0.5", edgecolor="0.5", label="MAE"), Patch(facecolor="white", edgecolor="0.5", hatch="////", label="RMSE")],
        loc="upper left", fontsize=6.2,
    )

    # (b) Volume Error (MAE & Median)
    ax_b = axes[0, 1]
    for i, (raw_key, st_key) in enumerate(ORDER_MODELS):
        col = st.MODELS[st_key]["color"]
        r = df_comp[df_comp["Model"] == raw_key].iloc[0]
        for j, (val, hatch) in enumerate([(r["Volume_MAE_pct"], None), (r["Volume_Median_pct"], "////")]):
            x0 = i + (j - 0.5) * width
            ax_b.bar(x0, val, width * 0.92, color=col if hatch is None else "white", edgecolor=col, hatch=hatch, lw=0.8)
            ax_b.text(x0, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(xtick_labels, fontsize=6.5)
    ax_b.set_ylabel("volume error (%)")
    ax_b.set_ylim(0, 7.6)
    ax_b.legend(
        handles=[Patch(facecolor="0.5", edgecolor="0.5", label="MAE"), Patch(facecolor="white", edgecolor="0.5", hatch="////", label="median")],
        loc="upper left", fontsize=6.2,
    )

    # (c) Energy MAE vs Pressure
    ax_c = axes[0, 2]
    for raw_key, st_key in ORDER_MODELS:
        sub = df_p[df_p["Model"] == raw_key].sort_values("Pressure_GPa")
        st.series(ax_c, sub["Pressure_GPa"], sub["Energy_MAE_meV"], st_key, line=True)
    ax_c.set_xlabel("pressure (GPa)")
    ax_c.set_ylabel("energy MAE (meV/atom)")

    # (d) Volume MAE vs Pressure
    ax_d = axes[1, 0]
    for raw_key, st_key in ORDER_MODELS:
        sub = df_p[df_p["Model"] == raw_key].sort_values("Pressure_GPa")
        st.series(ax_d, sub["Pressure_GPa"], sub["Volume_MAE_pct"], st_key, line=True)
    ax_d.set_xlabel("pressure (GPa)")
    ax_d.set_ylabel("volume MAE (%)")

    # (e) ECDF Energy Error
    ax_e = axes[1, 1]
    for raw_key, st_key in ORDER_MODELS:
        errs = np.sort(df_geom[f"{raw_key}_abs_dE_meV"].values)
        cdf = np.arange(1, len(errs) + 1) / len(errs)
        ax_e.step(errs, cdf, where="post", color=st.MODELS[st_key]["color"], lw=1.2, label=st.MODELS[st_key]["label"])
    ax_e.set_xscale("log")
    ax_e.grid(color="0.9", lw=0.5)
    ax_e.set_xlabel(r"$|\Delta E|$ (meV/atom)")
    ax_e.set_ylabel("fraction of states")
    ax_e.set_ylim(0, 1.02)
    ax_e.axvline(1.0, color="0.55", ls=":", lw=0.8)
    ax_e.axvline(2.0, color="0.55", ls=":", lw=0.8)

    # (f) ECDF Volume Error
    ax_f = axes[1, 2]
    v_dft = df_geom["DFT_Volume_ang3"].values
    for raw_key, st_key in ORDER_MODELS:
        v_errs = np.sort(np.abs(df_geom[f"{raw_key}_Volume_ang3"].values - v_dft) / v_dft * 100.0)
        cdf_v = np.arange(1, len(v_errs) + 1) / len(v_errs)
        ax_f.step(v_errs, cdf_v, where="post", color=st.MODELS[st_key]["color"], lw=1.2, label=st.MODELS[st_key]["label"])
    ax_f.set_xscale("log")
    ax_f.grid(color="0.9", lw=0.5)
    ax_f.set_xlim(1e-3, None)
    ax_f.set_xlabel("volume error (%)")
    ax_f.set_ylabel("fraction of states")
    ax_f.set_ylim(0, 1.02)
    ax_f.axvline(1.0, color="0.55", ls=":", lw=0.8)

    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcdef"[idx])

    st.legend_top(fig, axes, ["sio2", "dp", "mp0"])
    st.save(fig, str(FIGURES_DIR / "T_10_energy_volume_performance_scorecard"))
    plt.close(fig)
    print("Saved T_10_energy_volume_performance_scorecard.{pdf,png}")


def main():
    st.use()
    df_comp, df_p, df_geom = load_data()
    generate_latex_table(df_comp)
    plot_scorecard_figure(df_comp, df_p, df_geom)


if __name__ == "__main__":
    main()
