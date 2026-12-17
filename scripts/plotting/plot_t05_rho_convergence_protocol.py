#!/usr/bin/env python3
"""
Plot Test 05 RHO convergence protocol comparison (Tight FIRE+RFO vs DFT-matched RFO)
and compression/decompression/min-energy 4-panel summaries using mace_sio2_style.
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

MODELS = [("DFT (r2SCAN+rVV10)", "dft"), ("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def _dft_pulay_p(df: pd.DataFrame) -> pd.Series:
    fd = st.framework_density(48, df["Volume_ang3"])
    return st.dft_converged_pressure(df["Pressure_GPa"], fd)


def plot_4panel(df: pd.DataFrame, out_stem: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.6), sharex="col")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for raw_key, st_key in MODELS:
        sub = df[df["Model"] == raw_key].copy()
        if sub.empty:
            continue
        p = _dft_pulay_p(sub) if st_key == "dft" else sub["Pressure_GPa"]
        sub = sub.assign(P_plot=p).sort_values("P_plot")
        line = st_key != "dft"
        st.series(ax_a, sub["P_plot"], sub["Rel_Volume"], st_key, line=line)
        st.series(ax_b, sub["P_plot"], sub["a_ang"], st_key, line=line)
        st.series(ax_c, sub["P_plot"], sub["Delta"], st_key, line=line)

    dft_sub = df[df["Model"] == "DFT (r2SCAN+rVV10)"][["Pressure_GPa", "Volume_ang3"]].rename(columns={"Volume_ang3": "DFT_Vol"})
    for raw_key, st_key in MODELS[1:]:
        sub = pd.merge(df[df["Model"] == raw_key], dft_sub, on="Pressure_GPa").sort_values("Pressure_GPa")
        if sub.empty:
            continue
        err_pct = 100.0 * (sub["Volume_ang3"] - sub["DFT_Vol"]) / sub["DFT_Vol"]
        st.series(ax_d, sub["Pressure_GPa"], err_pct, st_key, line=True)

    ax_a.set_ylabel(r"$V / V_0$")
    ax_b.set_ylabel(r"lattice parameter $a$ ($\mathrm{\AA}$)")
    ax_c.set_ylabel(r"$\Delta$ ($\mathrm{\AA}$)")
    ax_d.axhline(0.0, color="0.4", ls=":", lw=0.8)
    ax_d.set_ylabel("volume error vs. DFT (%)")
    for ax in (ax_c, ax_d):
        ax.set_xlabel("pressure (GPa)")
    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])

    st.legend_top(fig, axes, ["dft", "sio2", "dp", "mp0"])
    st.save(fig, str(FIGURES_DIR / out_stem))
    plt.close(fig)


def plot_protocol_comparison(df_tight: pd.DataFrame, df_rfo: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.8), sharex="col")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    dft_t = df_tight[df_tight["Model"] == "DFT (r2SCAN+rVV10)"].copy()
    dft_t["P_plot"] = _dft_pulay_p(dft_t)
    dft_t = dft_t.sort_values("P_plot")
    st.series(ax_a, dft_t["P_plot"], dft_t["Rel_Volume"], "dft", line=False)
    st.series(ax_b, dft_t["P_plot"], dft_t["a_ang"], "dft", line=False)
    st.series(ax_c, dft_t["P_plot"], dft_t["Delta"], "dft", line=False)

    dft_vol = dft_t[["Pressure_GPa", "Volume_ang3"]].rename(columns={"Volume_ang3": "DFT_Vol"})
    handles = [plt.Line2D([], [], linestyle="none", **st.style("dft"))]

    for raw_key, st_key in MODELS[1:]:
        disp = st.MODELS[st_key]["label"]
        st_df = df_tight[df_tight["Model"] == raw_key].sort_values("Pressure_GPa")
        sr_df = df_rfo[df_rfo["Model"] == raw_key].sort_values("Pressure_GPa")

        kw_tight = st.style(st_key, label=f"{disp} (tight FIRE+RFO)")
        kw_rfo = st.style(st_key, linestyle="--", markerfacecolor="white", markeredgecolor=st.MODELS[st_key]["color"], label=f"{disp} (DFT-matched RFO)")

        ax_a.plot(st_df["Pressure_GPa"], st_df["Rel_Volume"], "-", **kw_tight)
        ax_a.plot(sr_df["Pressure_GPa"], sr_df["Rel_Volume"], **kw_rfo)

        ax_b.plot(st_df["Pressure_GPa"], st_df["a_ang"], "-", **kw_tight)
        ax_b.plot(sr_df["Pressure_GPa"], sr_df["a_ang"], **kw_rfo)

        ax_c.plot(st_df["Pressure_GPa"], st_df["Delta"], "-", **kw_tight)
        ax_c.plot(sr_df["Pressure_GPa"], sr_df["Delta"], **kw_rfo)

        mt = pd.merge(st_df, dft_vol, on="Pressure_GPa")
        mr = pd.merge(sr_df, dft_vol, on="Pressure_GPa")
        ax_d.plot(mt["Pressure_GPa"], 100.0 * (mt["Volume_ang3"] - mt["DFT_Vol"]) / mt["DFT_Vol"], "-", **kw_tight)
        ax_d.plot(mr["Pressure_GPa"], 100.0 * (mr["Volume_ang3"] - mr["DFT_Vol"]) / mr["DFT_Vol"], **kw_rfo)

        handles.append(plt.Line2D([], [], linestyle="-", **kw_tight))
        handles.append(plt.Line2D([], [], **kw_rfo))

    ax_a.set_ylabel(r"$V / V_0$")
    ax_b.set_ylabel(r"lattice parameter $a$ ($\mathrm{\AA}$)")
    ax_c.set_ylabel(r"$\Delta$ ($\mathrm{\AA}$)")
    ax_d.axhline(0.0, color="0.4", ls=":", lw=0.8)
    ax_d.set_ylabel("volume error vs. DFT (%)")
    for ax in (ax_c, ax_d):
        ax.set_xlabel("pressure (GPa)")
    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])

    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=0.9)
    st.save(fig, str(FIGURES_DIR / "T_05_RHO_convergence_protocol_comparison"))
    plt.close(fig)
    print("Saved T_05_RHO_convergence_protocol_comparison.{pdf,png}")


def main():
    st.use()
    rho_dir = DATA_DIR / "T05_RHO"
    df_comp = pd.read_csv(rho_dir / "T05_RHO_compression_models_vs_dft.tsv", sep="\t")
    df_decomp = pd.read_csv(rho_dir / "T05_RHO_decompression_models_vs_dft.tsv", sep="\t")
    df_min = pd.read_csv(rho_dir / "T05_RHO_min_energy_models_vs_dft.tsv", sep="\t")
    df_rfo_min = pd.read_csv(rho_dir / "T05_RHO_rfo_dft_min_energy_models_vs_dft.tsv", sep="\t")

    plot_4panel(df_comp, "T_05_RHO_4panel_compression")
    plot_4panel(df_decomp, "T_05_RHO_4panel_decompression")
    plot_4panel(df_min, "T_05_RHO_4panel_min_energy")
    plot_protocol_comparison(df_min, df_rfo_min)


if __name__ == "__main__":
    main()
