#!/usr/bin/env python3
"""
Plot Figure 1: 3-panel geometric classification of pure-silica frameworks
using mace_sio2_style.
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


def main():
    st.use_esi()
    df = pd.read_csv(DATA_DIR / "T00_compendium_728" / "zeolite_properties_0GPa_450K.tsv", sep="\t")

    fig, axes = plt.subplots(1, 3, figsize=(st.W_ESI, 2.7))
    cat_props = {
        "dense_phases": {"color": "#d62728", "marker": "o", "label": "Dense (qua, coe, cri, tri)", "s": 22},
        "small-medium-pore": {"color": "#1f77b4", "marker": "s", "label": "Small-medium (< 12MR)", "s": 20},
        "large-extra-large-pore": {"color": "#2ca02c", "marker": "^", "label": "Large / ELP (>= 12MR, ZEO-5)", "s": 25},
    }
    landmarks = {"COE", "QUA", "CRI", "TRI", "CHA", "LTA", "FER", "MFI", "AFI", "FAU", "ZEO-5", "OBW"}

    specs = [
        ("D_cavity_A", r"$D_{\mathrm{cavity}}$ ($\mathrm{\AA}$)", (-0.5, 16.5), landmarks),
        ("Pore_Volume_cm3_g", r"pore volume ($\mathrm{cm}^3\,\mathrm{g}^{-1}$)", (-0.02, 0.46), landmarks),
        ("Vol_dispersion_pct", r"$\sigma_V / \langle V \rangle$ (%)", (0.0, 6.5), {"COE", "QUA", "CRI", "TRI", "CHA", "LTA", "FER", "MFI", "AFI", "FAU", "ZEO-5", "AFX"}),
    ]

    handles = []
    for idx, (ax, (ycol, ylab, ylim, lms)) in enumerate(zip(axes, specs)):
        for cat, props in cat_props.items():
            sub = df[df["Category"] == cat]
            sc = ax.scatter(
                sub["FD_DFT"], sub[ycol],
                color=props["color"], marker=props["marker"], s=props["s"],
                edgecolors="white", linewidths=0.4, alpha=0.88,
                label=props["label"] if idx == 0 else None, zorder=3,
            )
            if idx == 0:
                handles.append(sc)
        for _, r in df.iterrows():
            if r["Framework"] in lms:
                dy = -8 if r["Framework"] in ("FAU", "QUA", "FER") else 5
                ax.annotate(
                    r["DisplayName"], (r["FD_DFT"], r[ycol]),
                    textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=5.5, zorder=5,
                )
        ax.set_xlabel(r"$\mathrm{FD}_{\mathrm{DFT}}$ (T / 1000 $\mathrm{\AA}^3$)")
        ax.set_ylabel(ylab)
        ax.set_xlim(9.0, 31.0)
        ax.set_ylim(*ylim)
        st.panel_label(ax, "abc"[idx])

    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
    st.save(fig, str(FIGURES_DIR / "T_00_ALL_zeolite_geometric_classification"))
    plt.close(fig)
    print("Saved T_00_ALL_zeolite_geometric_classification.{pdf,png}")


if __name__ == "__main__":
    main()
