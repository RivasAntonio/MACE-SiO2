#!/usr/bin/env python3
"""
Plot absolute energy error vs largest essential ring size (boxplots across all pressures
and faceted by pressure) using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

COMP_DIR = DATA_DIR / "T00_compendium_728"
MODEL_MAP = [
    ("MACE-SiO2", st.MODELS["sio2"]["label"], st.MODELS["sio2"]["color"]),
    ("DeepMD", st.MODELS["dp"]["label"], st.MODELS["dp"]["color"]),
    ("MACE-m0", st.MODELS["mp0"]["label"], st.MODELS["mp0"]["color"]),
]


def load_data():
    df = pd.read_csv(COMP_DIR / "T10_3model_geometry_and_rings_summary.tsv", sep="\t")
    records = []
    for _, row in df.iterrows():
        r_size = int(row["Biggest_Essential_Ring"])
        for raw_key, disp_lbl, _ in MODEL_MAP:
            records.append({
                "Topology": row["Topology"],
                "Pressure_GPa": float(row["Pressure_GPa"]),
                "Ring_Size": r_size,
                "Ring_Label": f"{r_size}MR",
                "Model": disp_lbl,
                "Absolute_Energy_Error_meV": float(row[f"{raw_key}_abs_dE_meV"]),
            })
    return pd.DataFrame(records)


def main():
    st.use()
    df_plot = load_data()
    ring_order = sorted(df_plot["Ring_Size"].unique())
    ring_labels = [f"{r}MR" for r in ring_order]
    order_disp = [disp for _, disp, _ in MODEL_MAP]
    palette = {disp: col for _, disp, col in MODEL_MAP}

    # 1. Aggregate Boxplot
    fig, ax = plt.subplots(figsize=(st.W2 * 0.85, 3.0))
    sns.boxplot(
        data=df_plot, x="Ring_Label", y="Absolute_Energy_Error_meV", hue="Model",
        hue_order=order_disp, palette=palette, order=ring_labels, ax=ax,
        showmeans=True,
        meanprops={"marker": "^", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4.5},
        flierprops={"marker": "o", "markersize": 2.0, "alpha": 0.45, "markeredgecolor": "none"},
        boxprops={"linewidth": 0.7, "alpha": 0.88}, whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7}, medianprops={"linewidth": 1.0, "color": "black"},
    )
    ax.set_yscale("log")
    ax.set_xlabel("largest essential ring size")
    ax.set_ylabel(r"$|\Delta E|$ (meV/atom)")
    ax.grid(True, which="both", axis="y", color="0.9", lw=0.4)
    counts = df_plot.groupby("Ring_Label")["Topology"].nunique()
    for idx, r_lab in enumerate(ring_labels):
        ax.text(idx, 0.012, f"N={counts.get(r_lab, 0)}", ha="center", va="bottom", fontsize=5.8, color="0.35")

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="^", color="w", markeredgecolor="black", markerfacecolor="white", ms=5, label="mean"))
    labels.append("mean")
    ax.legend(handles=handles, labels=labels, loc="upper right", fontsize=6.2, ncol=2)
    st.save(fig, str(FIGURES_DIR / "T_10_energy_error_vs_ring_size_boxplot_all_pressures"))
    plt.close(fig)

    # 2. Faceted 1x5 Boxplot by Pressure
    pressures = [-0.4, -0.2, 0.0, 1.0, 1.5]
    fig, axes = plt.subplots(1, 5, figsize=(st.W2, 2.5), sharey=True)
    for idx, (ax, p) in enumerate(zip(axes, pressures)):
        sub = df_plot[df_plot["Pressure_GPa"] == p]
        sns.boxplot(
            data=sub, x="Ring_Label", y="Absolute_Energy_Error_meV", hue="Model",
            hue_order=order_disp, palette=palette, order=ring_labels, ax=ax,
            showmeans=False,
            flierprops={"marker": "o", "markersize": 1.5, "alpha": 0.4, "markeredgecolor": "none"},
            boxprops={"linewidth": 0.6, "alpha": 0.88}, whiskerprops={"linewidth": 0.6},
            capprops={"linewidth": 0.6}, medianprops={"linewidth": 0.9, "color": "black"},
        )
        ax.set_yscale("log")
        ax.set_xlabel(f"$P={p:+.1f}$ GPa")
        ax.set_ylabel(r"$|\Delta E|$ (meV/atom)" if idx == 0 else "")
        ax.tick_params(axis="x", labelsize=5.5, rotation=45)
        ax.grid(True, which="both", axis="y", color="0.9", lw=0.4)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        st.panel_label(ax, "abcde"[idx])

    h, l = axes[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=7)
    st.save(fig, str(FIGURES_DIR / "T_10_energy_error_vs_ring_size_boxplot_by_pressure"))
    plt.close(fig)
    print("Saved T_10_energy_error_vs_ring_size_boxplot_{all_pressures,by_pressure}.{pdf,png}")


if __name__ == "__main__":
    main()
