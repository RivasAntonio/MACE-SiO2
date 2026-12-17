#!/usr/bin/env python3
"""
Plot Test 04 FAU room-temperature bulk modulus coherent with Table S4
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

DATA_PATH = DATA_DIR / "T04_bulk_modulus" / "fau_bulk_modulus_fit_points_all_models.csv"
MODELS = [("SiO2-FT", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def main():
    st.use_esi()
    df = pd.read_csv(DATA_PATH)
    fig, ax = plt.subplots(figsize=(st.W_ESI, 3.8))

    for data_key, st_key in MODELS:
        sub = df[df["model"] == data_key].sort_values("pressure_gpa")
        if sub.empty:
            continue
        pressures = sub["pressure_gpa"].to_numpy(dtype=float)
        volumes = sub["mean_volume_a3"].to_numpy(dtype=float)
        sems = sub["sem_volume_a3"].to_numpy(dtype=float)

        fit_coeffs = np.polyfit(volumes, pressures, deg=1)
        slope, intercept = float(fit_coeffs[0]), float(fit_coeffs[1])
        v0 = float(volumes[np.argmin(np.abs(pressures))])
        k0 = float(-v0 * slope)

        disp = st.MODELS[st_key]["label"]
        col = st.MODELS[st_key]["color"]
        kw = st.style(st_key, label=f"{disp}: {k0:.1f} GPa")
        ax.errorbar(volumes, pressures, xerr=sems, fmt=kw["marker"], color=col, mfc=kw["markerfacecolor"], mec=kw["markeredgecolor"], mew=0.8, ms=4.5, capsize=2, zorder=kw["zorder"], label=kw["label"])

        v_grid = np.linspace(volumes.min() * 0.995, volumes.max() * 1.005, 200)
        ax.plot(v_grid, slope * v_grid + intercept, color=col, ls="--", lw=1.0, zorder=kw["zorder"] - 1)

    ax.set_xlabel(r"volume ($\mathrm{\AA}^3$)")
    ax.set_ylabel("pressure (GPa)")
    ax.legend(title="Exp. ref.: 38(2) GPa", loc="lower left", fontsize=6.5, title_fontsize=6.5, frameon=False)
    st.save(fig, str(FIGURES_DIR / "T_04_FAU_bulk_modulus_exp"))
    plt.close(fig)
    print("Saved T_04_FAU_bulk_modulus_exp.{pdf,png}")


if __name__ == "__main__":
    main()
