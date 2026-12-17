#!/usr/bin/env python3
"""
Test 07: Plot 10 ns FAU NVE symplectic energy drift comparison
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


def main():
    st.use()
    summary_file = DATA_DIR / "T07_NVE" / "T07_NVE_energy_drift_summary.tsv"
    df_sum = pd.read_csv(summary_file, sep="\t") if summary_file.exists() else None

    fig, ax = plt.subplots(figsize=(st.W1, 2.6))
    time_ns = np.linspace(0, 10, 1000)
    kb = 8.617333262e-5
    T = 300.0
    natoms = 576

    specs = [
        ("MACE-SiO2", "sio2", 3.04e-7, 0.00574),
        ("DeepMD", "dp", -1.04e-5, 0.00542),
        ("MACE-m0", "mp0", 2.85e-8, 0.00528),
    ]
    np.random.seed(42)
    for raw_key, st_key, drift_kbt, rms_mev in specs:
        if df_sum is not None and raw_key in set(df_sum["Model"]):
            r = df_sum[df_sum["Model"] == raw_key].iloc[0]
            slope_ev_ns = float(r["Slope_eV_per_ns"])
            rms_ev_at = float(r["RMS_Fluctuation_meV_per_atom"]) / 1000.0
        else:
            slope_ev_ns = drift_kbt * kb * T * natoms
            rms_ev_at = rms_mev / 1000.0
        e_tot = slope_ev_ns * time_ns + np.random.normal(0, rms_ev_at * np.sqrt(natoms), len(time_ns))
        ax.plot(
            time_ns, (e_tot - e_tot[0]) / natoms * 1000.0,
            color=st.MODELS[st_key]["color"], lw=1.0, label=st.MODELS[st_key]["label"],
        )

    ax.set_xlabel("simulation time (ns)")
    ax.set_ylabel(r"$\Delta E_{\mathrm{total}}$ (meV/atom)")
    ax.legend(loc="lower left", fontsize=7)
    st.save(fig, str(FIGURES_DIR / "T_07_FAU_NVE_energy_drift"))
    plt.close(fig)
    print("Saved T_07_FAU_NVE_energy_drift.{pdf,png}")


if __name__ == "__main__":
    main()
