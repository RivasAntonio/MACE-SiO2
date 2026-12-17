#!/usr/bin/env python3
"""
Plot Four-Ring Building Unit Strain Scale (Si-O-Si angle, Si...Si distance, T4R preservation)
using mace_sio2_style.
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


def main():
    st.use_esi()
    npz = np.load(DATA_DIR / "T06_extra_large_pore" / "T06_SBU_strain_scale_4MR_T4R.npz")
    fau_angles, fau_sisi = npz["fau_angles"], npz["fau_sisi"]
    t4r_angles, t4r_sisi = npz["t4r_angles"], npz["t4r_sisi"]
    zeo5_angles, zeo5_sisi = npz["zeo5_angles"], npz["zeo5_sisi"]

    fig, axes = plt.subplots(1, 3, figsize=(st.W_ESI, 2.6))

    # (a) Si-O-Si angle distribution
    ax = axes[0]
    ax.hist(fau_angles, bins=36, density=True, alpha=0.5, color="#1f77b4", label=r"FAU ($\sim 148^\circ$)")
    ax.hist(t4r_angles, bins=36, density=True, alpha=0.6, color="#2ca02c", label=r"T4R/D4R ($\sim 141^\circ$)")
    ax.hist(zeo5_angles, bins=36, density=True, alpha=0.7, color="#d62728", label=r"ZEO-5 ($\sim 114^\circ$)")
    ax.axvline(148.0, color="#1f77b4", ls="--", lw=1.0)
    ax.axvline(141.0, color="#2ca02c", ls="--", lw=1.0)
    ax.axvline(114.0, color="#d62728", ls="--", lw=1.0)
    ax.set_xlabel(r"$\theta_{\mathrm{Si-O-Si}}$ ($^\circ$)")
    ax.set_ylabel("probability density")
    ax.legend(fontsize=6.0, loc="upper left")

    # (b) Trans-annular Si...Si distance
    ax = axes[1]
    ax.hist(fau_sisi, bins=30, density=True, alpha=0.5, color="#1f77b4", label="FAU")
    ax.hist(t4r_sisi, bins=30, density=True, alpha=0.6, color="#2ca02c", label="T4R/D4R")
    ax.hist(zeo5_sisi, bins=30, density=True, alpha=0.7, color="#d62728", label="ZEO-5")
    ax.axvline(3.10, color="#1f77b4", ls="--", lw=1.0)
    ax.axvline(2.70, color="#d62728", ls="--", lw=1.0)
    ax.set_xlabel(r"$d_{\mathrm{Si}\cdots\mathrm{Si}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel("probability density")
    ax.legend(fontsize=6.0, loc="upper left")

    # (c) T4R preservation across temperatures
    ax = axes[2]
    frameworks = ["AST_T4R\n(16)", "BEC_T4R\n(16)", "LTA_T4R\n(24)"]
    x = np.arange(len(frameworks))
    width = 0.25
    r1 = ax.bar(x - width, [100.0, 100.0, 100.0], width, label="10 K", color="#1f77b4", edgecolor="white", lw=0.5)
    r2 = ax.bar(x, [100.0, 100.0, 100.0], width, label="300 K", color="#ff7f0e", edgecolor="white", lw=0.5)
    r3 = ax.bar(x + width, [98.8, 96.3, 97.5], width, label="800 K", color="#2ca02c", edgecolor="white", lw=0.5)
    ax.set_ylabel("T4R preservation (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(frameworks, fontsize=6.5)
    ax.set_ylim(0, 122)
    ax.axhline(100.0, color="0.55", ls="--", lw=0.8)
    ax.legend(fontsize=6.0, loc="lower right")
    for rects in (r1, r2, r3):
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=5.5)

    for idx, ax in enumerate(axes):
        st.panel_label(ax, "abc"[idx])

    st.save(fig, str(FIGURES_DIR / "T_06_SBU_strain_scale_4MR_T4R"))
    plt.close(fig)
    print("Saved T_06_SBU_strain_scale_4MR_T4R.{pdf,png}")


if __name__ == "__main__":
    main()
