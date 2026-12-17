#!/usr/bin/env python3
"""
Plot CHA thermal expansion cell parameters (a, c, Volume vs Temperature)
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
    sim = pd.read_csv(nte_dir / "simulated_CHA_cell.tsv", sep="\t")
    exp = pd.read_csv(nte_dir / "T01_experimental_CHA_Thermal_expansion.tsv", sep="\t")
    exp.columns = [c.strip() for c in exp.columns]

    sim["a_plot"] = np.where(sim["a(A)"] > 15.0, sim["a(A)"] / 2.0, sim["a(A)"])
    sim["c_plot"] = np.where(sim["c(A)"] > 20.0, sim["c(A)"] / 2.0, sim["c(A)"])
    sim["a_err_plot"] = np.where(sim["a(A)"] > 15.0, sim["a_sem"] / 2.0, sim["a_sem"])
    sim["c_err_plot"] = np.where(sim["c(A)"] > 20.0, sim["c_sem"] / 2.0, sim["c_sem"])

    v_scale = np.where(sim["Volume(A^3)"] > 12000.0, 8.0, np.where(sim["Volume(A^3)"] > 3000.0, 4.0, 1.0))
    sim["V_plot"] = sim["Volume(A^3)"] / v_scale
    sim["V_err_plot"] = sim["V_sem"] / v_scale

    fig, axes = plt.subplots(1, 3, figsize=(st.W_ESI, 2.6), sharex=True)

    handles = []
    # Experimental reference first
    h_exp = axes[0].errorbar(
        exp["T (K)"], exp["a [Å]"], yerr=exp["error_a [Å]"],
        marker="s", ms=4.0, lw=1.0, ls="--", color="#444444", mfc="white", mec="#444444", mew=0.8,
        capsize=2, label="Exp. (XRD)", zorder=6,
    )
    axes[1].errorbar(
        exp["T (K)"], exp["c [Å]"], yerr=exp["error_c [Å]"],
        marker="s", ms=4.0, lw=1.0, ls="--", color="#444444", mfc="white", mec="#444444", mew=0.8,
        capsize=2, zorder=6,
    )
    axes[2].errorbar(
        exp["T (K)"], exp["Volume [Å³]"], yerr=exp["error_Volume [Å³]"],
        marker="s", ms=4.0, lw=1.0, ls="--", color="#444444", mfc="white", mec="#444444", mew=0.8,
        capsize=2, zorder=6,
    )
    handles.append(h_exp)

    for raw_name, st_key in [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]:
        grp = sim[sim["model"].map(lambda m: MODEL_KEY_MAP.get(m) == st_key)].sort_values("T(K)")
        if grp.empty:
            continue
        kw = st.style(st_key)
        h_m = axes[0].errorbar(grp["T(K)"], grp["a_plot"], yerr=grp["a_err_plot"], ls="-", lw=1.2, capsize=2, **kw)
        axes[1].errorbar(grp["T(K)"], grp["c_plot"], yerr=grp["c_err_plot"], ls="-", lw=1.2, capsize=2, **kw)
        axes[2].errorbar(grp["T(K)"], grp["V_plot"], yerr=grp["V_err_plot"], ls="-", lw=1.2, capsize=2, **kw)
        handles.append(h_m)

    axes[0].set_ylabel(r"$a$ ($\mathrm{\AA}$)")
    axes[1].set_ylabel(r"$c$ ($\mathrm{\AA}$)")
    axes[2].set_ylabel(r"volume ($\mathrm{\AA}^3$)")
    for idx, ax in enumerate(axes):
        ax.set_xlabel("temperature (K)")
        st.panel_label(ax, "abc"[idx])

    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=7, handletextpad=0.4, columnspacing=1.2)
    st.save(fig, str(FIGURES_DIR / "T_01_CHA_cell_parameters"))
    plt.close(fig)
    print("Saved T_01_CHA_cell_parameters.{pdf,png}")


if __name__ == "__main__":
    main()
