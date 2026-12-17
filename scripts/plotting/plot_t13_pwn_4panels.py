#!/usr/bin/env python3
"""
Plot Test 13 PST-29 (PWN) 4-panel compression, decompression, and minimum-energy figures
using mace_sio2_style and DFT Pulay pressure correction.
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


def plot_4panel(df: pd.DataFrame, out_stem: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.6), sharex="col")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for raw_key, st_key in MODELS:
        sub = df[df["Model"] == raw_key].copy()
        if sub.empty:
            continue
        p = st.dft_converged_pressure(sub["Pressure_GPa"], st.framework_density(240, sub["Volume_A3"])) if st_key == "dft" else sub["Pressure_GPa"]
        sub = sub.assign(P_plot=p).sort_values("P_plot")
        line = st_key != "dft"
        st.series(ax_a, sub["P_plot"], sub["V_V0"], st_key, line=line)
        st.series(ax_b, sub["P_plot"], sub["a_A"], st_key, line=line)
        st.series(ax_c, sub["P_plot"], sub["Delta_8MR_A"], st_key, line=line)

    dft_v = df[df["Model"] == "DFT (r2SCAN+rVV10)"][["Pressure_GPa", "Volume_A3"]].rename(columns={"Volume_A3": "DFT_Vol"})
    for raw_key, st_key in MODELS[1:]:
        sub = pd.merge(df[df["Model"] == raw_key], dft_v, on="Pressure_GPa").sort_values("Pressure_GPa")
        if sub.empty:
            continue
        err_pct = 100.0 * (sub["Volume_A3"] - sub["DFT_Vol"]) / sub["DFT_Vol"]
        st.series(ax_d, sub["Pressure_GPa"], err_pct, st_key, line=True)

    ax_a.set_ylabel(r"$V / V_0$")
    ax_b.set_ylabel(r"lattice constant $a$ ($\mathrm{\AA}$)")
    ax_c.set_ylabel(r"$\Delta$ ($\mathrm{\AA}$)")
    ax_d.axhline(0.0, color="0.4", ls=":", lw=0.8)
    ax_d.set_ylabel("relative volume error (%)")
    for ax in (ax_c, ax_d):
        ax.set_xlabel("pressure (GPa)")
    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])

    st.legend_top(fig, axes, ["dft", "sio2", "dp", "mp0"])
    st.save(fig, str(FIGURES_DIR / out_stem))
    plt.close(fig)


def main():
    st.use()
    pwn_dir = DATA_DIR / "T13_PST29_PWN"
    for suffix, out_stem in [
        ("compression", "T_13_PWN_4panel_compression"),
        ("decompression", "T_13_PWN_4panel_decompression"),
        ("min_energy", "T_13_PWN_4panel_min_energy"),
    ]:
        df = pd.read_csv(pwn_dir / f"T13_PWN_{suffix}_models_vs_dft.tsv", sep="\t")
        plot_4panel(df, out_stem)
    print("Saved T_13_PWN_4panel_{compression,decompression,min_energy}.{pdf,png}")


if __name__ == "__main__":
    main()
