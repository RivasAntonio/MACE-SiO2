#!/usr/bin/env python3
"""
Benchmark 33 unseen large and extra-large pore zeolites (zero-shot transfer)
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

COMP_DIR = DATA_DIR / "T00_compendium_728"
ORDER_MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]
UNSEEN_LARGE_ELP = [
    "AET", "AFI", "AFR", "AFS", "AFY", "ATN", "ATS", "BEA", "BEC", "BPH",
    "CFI", "CON", "DON", "EMT", "ETR", "EZT", "FAU", "GME", "GON", "IFO",
    "IFY", "ITT", "IWS", "IWW", "LTL", "MAZ", "MEI", "MSO", "OSI", "POR",
    "POS", "PTO", "SOF", "SOR",
]


def compute_metrics(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return np.nan, np.nan, np.nan, np.nan
    mae = np.mean(np.abs(yp - yt))
    rmse = np.sqrt(np.mean((yp - yt) ** 2))
    me = np.mean(yp - yt)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = 1.0 - (np.sum((yp - yt) ** 2) / ss_tot) if ss_tot > 0 else np.nan
    return mae, rmse, me, r2


def main():
    st.use()
    df = pd.read_csv(COMP_DIR / "T10_3model_geometry_and_rings_summary.tsv", sep="\t")
    df_unseen = df[df["Topology"].isin(UNSEEN_LARGE_ELP)].copy()

    panels = [
        ("DFT_Energy_per_atom_eV", "_Energy_per_atom_eV", r"DFT $E$ (eV/atom)", r"MLFF $E$ (eV/atom)", "meV/atom", 1000.0, False),
        ("DFT_FD", "_FD", r"DFT FD (T/1000 $\mathrm{\AA}^3$)", r"MLFF FD (T/1000 $\mathrm{\AA}^3$)", r"T/1000 $\mathrm{\AA}^3$", 1.0, True),
        ("DFT_Volume_ang3", "_Volume_ang3", r"DFT $V$ ($\mathrm{\AA}^3$)", r"MLFF $V$ ($\mathrm{\AA}^3$)", r"$\mathrm{\AA}^3$", 1.0, True),
        ("DFT_d_SiO_ang", "_d_SiO_ang", r"DFT $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)", r"MLFF $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)", r"m$\mathrm{\AA}$", 1000.0, True),
        ("DFT_O_Si_O_deg", "_O_Si_O_deg", r"DFT $\langle \theta_{\mathrm{O-Si-O}} \rangle$ ($^\circ$)", r"MLFF $\langle \theta_{\mathrm{O-Si-O}} \rangle$ ($^\circ$)", r"$^\circ$", 1.0, False),
        ("DFT_Si_O_Si_deg", "_Si_O_Si_deg", r"DFT $\langle \theta_{\mathrm{Si-O-Si}} \rangle$ ($^\circ$)", r"MLFF $\langle \theta_{\mathrm{Si-O-Si}} \rangle$ ($^\circ$)", r"$^\circ$", 1.0, True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(st.W2, 4.8))
    all_metrics = []

    for idx, (ax, (dft_col, m_suf, xlab, ylab, stat_u, mult, eq_asp)) in enumerate(zip(axes.flat, panels)):
        x = df_unseen[dft_col].values
        vmin, vmax = x.min(), x.max()
        for raw_key, _ in ORDER_MODELS:
            y = df_unseen[f"{raw_key}{m_suf}"].values
            vmin, vmax = min(vmin, y.min()), max(vmax, y.max())
        span = vmax - vmin
        lmin, lmax = vmin - 0.05 * span, vmax + 0.05 * span

        ax.plot([lmin, lmax], [lmin, lmax], "k--", lw=0.8, alpha=0.7, zorder=1)
        mae_lines = []
        for raw_key, st_key in ORDER_MODELS:
            y = df_unseen[f"{raw_key}{m_suf}"].values
            mae, rmse, me, r2 = compute_metrics(x, y)
            all_metrics.append({"Property": ylab, "Model": raw_key, "MAE": mae * mult, "RMSE": rmse * mult, "ME": me * mult, "R2": r2, "Unit": stat_u})
            disp = st.MODELS[st_key]["label"]
            mae_lines.append(f"{disp}: {mae * mult:.2f}")
            ax.scatter(
                x, y,
                color=st.MODELS[st_key]["color"], marker=st.MODELS[st_key]["marker"],
                edgecolors="white", linewidths=0.4, s=16, alpha=0.72, zorder=st.MODELS[st_key]["zorder"],
            )

        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_xlim(lmin, lmax)
        ax.set_ylim(lmin, lmax)
        if eq_asp:
            ax.set_aspect("equal", "box")
        st.panel_label(ax, "abcdef"[idx])
        tx, ty, ha, va = (0.96, 0.04, "right", "bottom") if idx == 0 else (0.04, 0.96, "left", "top")
        ax.text(tx, ty, f"MAE ({stat_u}):\n" + "\n".join(mae_lines), transform=ax.transAxes, ha=ha, va=va, fontsize=5.5)

    handles = [
        plt.Line2D([], [], linestyle="none", marker=st.MODELS[sk]["marker"], color=st.MODELS[sk]["color"],
                   markerfacecolor=st.MODELS[sk]["color"], markeredgecolor="white", markeredgewidth=0.5, markersize=5, label=st.MODELS[sk]["label"])
        for _, sk in ORDER_MODELS
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=7, handletextpad=0.4, columnspacing=1.2)
    st.save(fig, str(FIGURES_DIR / "T_10_unseen_large_pore_parity_6panel"))
    plt.close(fig)

    pd.DataFrame(all_metrics).to_csv(COMP_DIR / "unseen_large_pore_parity_metrics.tsv", sep="\t", index=False)
    print("Saved T_10_unseen_large_pore_parity_6panel.{pdf,png}")


if __name__ == "__main__":
    main()
