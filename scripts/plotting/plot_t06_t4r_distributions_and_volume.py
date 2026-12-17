#!/usr/bin/env python3
"""
Plot Test 06 T4R SBU distributions (Si-O, Si-O-Si) and NPT volume vs time
for AST_T4R, BEC_T4R, and LTA_T4R using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

TEMP_LABELS = {"10K": "10 K NPT", "300K": "300 K NPT", "800K": "800 K NPT"}
TEMP_COLORS = {"10K": "#1f77b4", "300K": "#ff7f0e", "800K": "#2ca02c"}


def main():
    st.use_esi()
    npz = np.load(DATA_DIR / "T06_extra_large_pore" / "T06_T4R_distributions_and_volume.npz")

    for fw in ["AST", "BEC", "LTA"]:
        # 1. Si-O distribution
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        for t in ["10K", "300K", "800K"]:
            k = f"{fw}_{t}_SiO"
            if k in npz:
                ax.hist(npz[k], bins=60, density=True, histtype="step", lw=1.2, color=TEMP_COLORS[t], label=TEMP_LABELS[t])
        if f"{fw}_opt_SiO" in npz:
            ax.axvline(float(np.mean(npz[f"{fw}_opt_SiO"])), color="black", ls="--", lw=1.0, label="0 K (opt.)")
        ax.set_xlabel(r"$d_{\mathrm{Si-O}}$ ($\mathrm{\AA}$)")
        ax.set_ylabel("probability density")
        ax.legend(fontsize=6.5)
        st.save(fig, str(FIGURES_DIR / f"T_06_{fw}_T4R_SiO_distribution"))
        plt.close(fig)

        # 2. Si-O-Si distribution
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        for t in ["10K", "300K", "800K"]:
            k = f"{fw}_{t}_SiOSi"
            if k in npz:
                ax.hist(npz[k], bins=60, density=True, histtype="step", lw=1.2, color=TEMP_COLORS[t], label=TEMP_LABELS[t])
        if f"{fw}_opt_SiOSi" in npz:
            ax.axvline(float(np.mean(npz[f"{fw}_opt_SiOSi"])), color="black", ls="--", lw=1.0, label="0 K (opt.)")
        ax.set_xlabel(r"$\theta_{\mathrm{Si-O-Si}}$ ($^\circ$)")
        ax.set_ylabel("probability density")
        ax.legend(fontsize=6.5)
        st.save(fig, str(FIGURES_DIR / f"T_06_{fw}_T4R_SiOSi_distribution"))
        plt.close(fig)

        # 3. Volume vs time (sequential 10K -> 300K -> 800K)
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        offset = 0
        for t in ["10K", "300K", "800K"]:
            vk = f"{fw}_vol_{t}"
            if vk in npz:
                vols = npz[vk]
                x = np.arange(len(vols)) + offset
                ax.plot(x, vols, lw=1.0, color=TEMP_COLORS[t], label=TEMP_LABELS[t])
                offset += len(vols)
                if t != "800K":
                    ax.axvline(offset, color="0.55", ls="--", lw=0.8)
        ax.set_xlabel("sampled frame index")
        ax.set_ylabel(r"volume ($\mathrm{\AA}^3$)")
        ax.legend(fontsize=6.5)
        st.save(fig, str(FIGURES_DIR / f"T_06_{fw}_T4R_volume_vs_time"))
        plt.close(fig)

    print("Saved T_06_{AST,BEC,LTA}_T4R_{SiO_distribution,SiOSi_distribution,volume_vs_time}.{pdf,png}")


if __name__ == "__main__":
    main()
