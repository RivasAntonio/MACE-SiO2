#!/usr/bin/env python3
"""
Plot Test 09 ITE (-0.40 GPa, 450 K) PoreBlazer properties comparison
using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

SERIES_CFG = [
    ("DFT (Ground Truth)", "dft", True),
    ("MACE-SiO2", "sio2", False),
    ("DeepMD", "dp", False),
    ("MACE-m0", "mp0", False),
]


def plot_kde(ax, models_data, col_name, xlabel, x_limits, dft_val_ref, iza_ref=None):
    xmin, xmax = x_limits
    grid = np.linspace(xmin, xmax, 400)
    for raw_key, st_key, is_dft in SERIES_CFG:
        vals = models_data[raw_key][col_name].dropna().to_numpy()
        if len(vals) < 2:
            continue
        pdf = gaussian_kde(vals)(grid)
        col = st.MODELS[st_key]["color"]
        lbl = st.MODELS[st_key]["label"]
        if is_dft:
            ax.plot(grid, pdf, color=col, lw=1.4, label=lbl, zorder=5)
            ax.fill_between(grid, 0, pdf, color=col, alpha=0.10, zorder=2)
        else:
            ax.plot(grid, pdf, color=col, lw=1.2, label=lbl, zorder=4)
    ax.axvline(dft_val_ref, color="black", ls="--", lw=0.9, alpha=0.75)
    if iza_ref is not None:
        ax.axvline(iza_ref, color="#d62728", ls=":", lw=1.1, label=r"IZA ($7.47\ \mathrm{\AA}$)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("probability density")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(bottom=0)


def main():
    st.use()
    ite_dir = DATA_DIR / "T09_ITE"
    df_raw = pd.read_csv(ite_dir / "T09_ITE_PoreBlazer_raw_frames.tsv", sep="\t")

    models_data = {
        "DFT (Ground Truth)": df_raw[df_raw["Model"] == "DFT (Ground Truth)"],
        "MACE-SiO2": df_raw[df_raw["Model"].isin(["SiO2-FT", "MACE-SiO2"])],
        "DeepMD": df_raw[df_raw["Model"] == "DeepMD"],
        "MACE-m0": df_raw[df_raw["Model"] == "MACE-m0"],
    }

    dft_sub = models_data["DFT (Ground Truth)"]
    dft_v_mean = float(dft_sub["V_cell_A3"].mean())
    dft_lcd_mean = float(dft_sub["LCD_A"].mean())
    dft_vpo_mean = float(dft_sub["V_PO_tot_cm3_g"].mean())
    dft_sac_mean = float(dft_sub["S_AC_tot_m2_g"].mean())

    summary_rows = []
    for name, sub in models_data.items():
        vm, vs = float(sub["V_cell_A3"].mean()), float(sub["V_cell_A3"].std())
        lm, ls = float(sub["LCD_A"].mean()), float(sub["LCD_A"].std())
        pm, ps = float(sub["V_PO_tot_cm3_g"].mean()), float(sub["V_PO_tot_cm3_g"].std())
        sm, ss = float(sub["S_AC_tot_m2_g"].mean()), float(sub["S_AC_tot_m2_g"].std())
        summary_rows.append({
            "Model": name, "Volume_Mean_A3": vm, "Volume_Std_A3": vs, "Volume_Err_pct": (vm - dft_v_mean) / dft_v_mean * 100.0,
            "LCD_Mean_A": lm, "LCD_Std_A": ls, "LCD_Err_pct": (lm - dft_lcd_mean) / dft_lcd_mean * 100.0,
            "V_PO_Mean_cm3_g": pm, "V_PO_Std_cm3_g": ps, "V_PO_Err_pct": (pm - dft_vpo_mean) / dft_vpo_mean * 100.0,
            "S_AC_Mean_m2_g": sm, "S_AC_Std_m2_g": ss, "S_AC_Err_pct": (sm - dft_sac_mean) / dft_sac_mean * 100.0,
        })
    pd.DataFrame(summary_rows).to_csv(ite_dir / "T09_ITE_properties_neg_0.40GPa_summary.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.6))
    plot_kde(axes[0, 0], models_data, "V_cell_A3", r"unit cell volume ($\mathrm{\AA}^3$)", (7850, 8350), dft_v_mean)
    plot_kde(axes[0, 1], models_data, "LCD_A", r"largest cavity diameter ($\mathrm{\AA}$)", (7.25, 7.95), dft_lcd_mean, iza_ref=7.47)
    plot_kde(axes[1, 0], models_data, "V_PO_tot_cm3_g", r"pore volume $V_{\mathrm{PO}}$ ($\mathrm{cm}^3/\mathrm{g}$)", (0.235, 0.270), dft_vpo_mean)
    plot_kde(axes[1, 1], models_data, "S_AC_tot_m2_g", r"surface area $S_{\mathrm{AC}}$ ($\mathrm{m}^2/\mathrm{g}$)", (445, 545), dft_sac_mean)

    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=0.9)
    st.save(fig, str(FIGURES_DIR / "T_09_ITE_properties_neg_0.40GPa_comparison"))
    plt.close(fig)
    print("Saved T_09_ITE_properties_neg_0.40GPa_comparison.{pdf,png}")


if __name__ == "__main__":
    main()
