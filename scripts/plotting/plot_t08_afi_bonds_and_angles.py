#!/usr/bin/env python3
"""
Plot Test 08 AFI structural parameters vs pressure and Si-O-Si angle distributions
using mace_sio2_style and DFT Pulay pressure correction.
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

AFI_DATA = DATA_DIR / "T08_T12_AFI"
EXP_SIOSI_REF = 152.7
MLFF_MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def main():
    st.use()
    df_summary = pd.read_csv(AFI_DATA / "T08_AFI_bonds_and_angles_summary.tsv", sep="\t")
    df_dft_ref = pd.read_csv(AFI_DATA / "dft_afi_r2scan_pressure_summary.tsv", sep="\t")
    p_pulay_map = dict(
        zip(
            df_dft_ref["Pressure_GPa"],
            st.dft_converged_pressure(df_dft_ref["Pressure_GPa"], st.framework_density(24, df_dft_ref["Volume_unit_A3"])),
        )
    )
    hist_npz = np.load(AFI_DATA / "T08_afi_siosi_histograms.npz")

    # Figure 1: 2x2 Structural Parameters vs Pressure
    fig, axes = plt.subplots(2, 2, figsize=(st.W2, 4.6), sharex="col")
    ax_sio, ax_osio = axes[0, 0], axes[0, 1]
    ax_siosi, ax_siosi_std = axes[1, 0], axes[1, 1]

    df_dft_sub = df_summary[df_summary["Model"] == "DFT"].copy()
    if not df_dft_sub.empty:
        df_dft_sub["P_plot"] = df_dft_sub["Pressure_GPa"].map(lambda p: p_pulay_map.get(p, p))
        df_dft_sub = df_dft_sub.sort_values("P_plot")
        st.series(ax_sio, df_dft_sub["P_plot"], df_dft_sub["Si_O_mean"], "dft", line=False)
        st.series(ax_osio, df_dft_sub["P_plot"], df_dft_sub["O_Si_O_std"], "dft", line=False)
        st.series(ax_siosi, df_dft_sub["P_plot"], df_dft_sub["Si_O_Si_mean"], "dft", line=False)
        st.series(ax_siosi_std, df_dft_sub["P_plot"], df_dft_sub["Si_O_Si_std"], "dft", line=False)

    ax_siosi.axhline(EXP_SIOSI_REF, color="0.4", ls=":", lw=1.0, zorder=2)

    handles = [plt.Line2D([], [], linestyle="none", **st.style("dft"))]
    for raw_key, st_key in MLFF_MODELS:
        disp = st.MODELS[st_key]["label"]
        col = st.MODELS[st_key]["color"]
        mk = st.MODELS[st_key]["marker"]
        sub_ns = df_summary[(df_summary["Model"] == raw_key) & (df_summary["Protocol"] == "No Symmetry")]
        c_ns = sub_ns[sub_ns["Direction"] == "compression"].sort_values("Pressure_GPa")
        d_ns = sub_ns[sub_ns["Direction"] == "decompression"].sort_values("Pressure_GPa")

        kw_c = st.style(st_key, label=f"{disp} (comp.)")
        kw_d = st.style(st_key, linestyle="--", markerfacecolor="white", markeredgecolor=col, label=f"{disp} (decomp.)")
        for ax_p, col_name in [(ax_sio, "Si_O_mean"), (ax_osio, "O_Si_O_std"), (ax_siosi, "Si_O_Si_mean"), (ax_siosi_std, "Si_O_Si_std")]:
            ax_p.plot(c_ns["Pressure_GPa"], c_ns[col_name], "-", **kw_c)
            ax_p.plot(d_ns["Pressure_GPa"], d_ns[col_name], **kw_d)
        handles.append(plt.Line2D([], [], linestyle="-", **kw_c))
        handles.append(plt.Line2D([], [], **kw_d))

    ax_sio.set_ylabel(r"$\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax_osio.set_ylabel(r"$\sigma(\theta_{\mathrm{O-Si-O}})$ ($^\circ$)")
    ax_siosi.set_ylabel(r"$\langle \theta_{\mathrm{Si-O-Si}} \rangle$ ($^\circ$)")
    ax_siosi_std.set_ylabel(r"$\sigma(\theta_{\mathrm{Si-O-Si}})$ ($^\circ$)")
    for ax in (ax_siosi, ax_siosi_std):
        ax.set_xlabel("pressure (GPa)")
    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])

    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=0.9)
    st.save(fig, str(FIGURES_DIR / "T_08_AFI_structural_parameters_vs_pressure"))
    plt.close(fig)

    # Figure 2: 3x3 Si-O-Si Distributions
    fig, axes = plt.subplots(3, 3, figsize=(st.W2, 5.4), sharex=True, sharey=False)
    pressures_to_plot = [
        ("compression", 0.0, "0.0 GPa (comp.)"),
        ("compression", 5.0, "5.0 GPa (comp.)"),
        ("decompression", 0.0, "0.0 GPa (decomp.)"),
    ]
    bins = np.linspace(105, 185, 21)
    for row_idx, (raw_key, st_key) in enumerate(MLFF_MODELS):
        disp = st.MODELS[st_key]["label"]
        col = st.MODELS[st_key]["color"]
        for col_idx, (direct, p_val, label_p) in enumerate(pressures_to_plot):
            ax = axes[row_idx, col_idx]
            siosi_angles = hist_npz[f"{raw_key}__{direct}__{p_val:.1f}"]
            ax.hist(siosi_angles, bins=bins, color=col, alpha=0.65, edgecolor="white", lw=0.5, density=True, label=disp)
            ax.axvline(EXP_SIOSI_REF, color="black", ls=":", lw=1.0, label=f"Exp. ({EXP_SIOSI_REF}°)", zorder=6)
            mean_model = float(np.mean(siosi_angles))
            ax.axvline(mean_model, color=col, ls="--", lw=1.1, label=f"Mean ({mean_model:.1f}°)", zorder=5)
            dft_key = f"DFT__{p_val:.1f}"
            if direct == "compression" and dft_key in hist_npz:
                mean_dft = float(np.mean(hist_npz[dft_key]))
                ax.axvline(mean_dft, color="0.3", ls="-", lw=1.0, label=f"DFT ({mean_dft:.1f}°)", zorder=4)
            ax.set_xlim(105, 185)
            ax.legend(fontsize=5.5, loc="upper left")
            ax.text(0.97, 0.94, label_p, transform=ax.transAxes, ha="right", va="top", fontsize=6.0)
            st.panel_label(ax, "abcdefghi"[3 * row_idx + col_idx])
            if row_idx == 2:
                ax.set_xlabel(r"$\theta_{\mathrm{Si-O-Si}}$ ($^\circ$)")
            if col_idx == 0:
                ax.set_ylabel("probability density")

    st.save(fig, str(FIGURES_DIR / "T_08_AFI_bond_and_angle_distributions"))
    plt.close(fig)
    print("Saved T_08_AFI_structural_parameters_vs_pressure.{pdf,png} and T_08_AFI_bond_and_angle_distributions.{pdf,png}")


if __name__ == "__main__":
    main()
