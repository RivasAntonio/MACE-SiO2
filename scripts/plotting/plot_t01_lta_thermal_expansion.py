#!/usr/bin/env python3
"""
Plot LTA thermal expansion curve (a and Volume vs Temperature)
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

MODEL_KEY_MAP = {"MACE-SiO2": "sio2", "SiO2-FT": "sio2", "DeepMD": "dp", "MACE-m0": "mp0"}


def main():
    st.use_esi()
    nte_dir = DATA_DIR / "T01_NTE"
    sim = pd.read_csv(nte_dir / "simulated_LTA_cell.tsv", sep="\t")
    exp = pd.read_csv(nte_dir / "experimental_LTA_Thermal_expansion.csv", sep="\t")
    exp.columns = [c.strip() for c in exp.columns]

    a_scale = np.where(sim["a(A)"] > 15.0, 2.0, 1.0)
    v_scale = np.where(sim["Volume(A^3)"] > 3000.0, 8.0, 1.0)
    sim["a_plot"] = sim["a(A)"] / a_scale
    sim["a_err_plot"] = sim["a_sem"] / a_scale
    sim["V_plot"] = sim["Volume(A^3)"] / v_scale
    sim["V_err_plot"] = sim["V_sem"] / v_scale

    fig, axes = plt.subplots(1, 2, figsize=(st.W_ESI, 2.8), sharex=True)

    handles = []
    h_exp = axes[0].errorbar(
        exp["T(K)"], exp["Lattice (A)"], yerr=exp["Error(Lattice)"],
        marker="s", ms=4.0, lw=1.0, ls="--", color="#444444", mfc="white", mec="#444444", mew=0.8,
        capsize=2, label="Exp.", zorder=6,
    )
    axes[1].errorbar(
        exp["T(K)"], exp["Volume(A³)"], yerr=exp["Error Volume( A³)"],
        marker="s", ms=4.0, lw=1.0, ls="--", color="#444444", mfc="white", mec="#444444", mew=0.8,
        capsize=2, zorder=6,
    )
    handles.append(h_exp)

    for st_key in ["sio2", "dp", "mp0"]:
        grp = sim[sim["model"].map(lambda m: MODEL_KEY_MAP.get(m) == st_key)].sort_values("T(K)")
        if grp.empty:
            continue
        kw = st.style(st_key)
        h_m = axes[0].errorbar(grp["T(K)"], grp["a_plot"], yerr=grp["a_err_plot"], ls="-", lw=1.2, capsize=2, **kw)
        axes[1].errorbar(grp["T(K)"], grp["V_plot"], yerr=grp["V_err_plot"], ls="-", lw=1.2, capsize=2, **kw)
        handles.append(h_m)

    axes[0].set_ylabel(r"$a$ ($\mathrm{\AA}$)")
    axes[1].set_ylabel(r"volume ($\mathrm{\AA}^3$)")
    for idx, ax in enumerate(axes):
        ax.set_xlabel("temperature (K)")
        st.panel_label(ax, "ab"[idx])

    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=7, handletextpad=0.4, columnspacing=1.2)
    st.save(fig, str(FIGURES_DIR / "T_01_LTA_thermal_expansion_curve"))
    plt.close(fig)
    print("Saved T_01_LTA_thermal_expansion_curve.{pdf,png}")


if __name__ == "__main__":
    main()
