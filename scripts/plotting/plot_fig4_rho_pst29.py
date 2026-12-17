#!/usr/bin/env python3
"""
Generate the combined 2x2 Figure 5 (F05_rho_pwn) and the 4 standalone single-column
panels (T_05_RHO_fig4a/b, T_13_PWN_fig4c/d, plus canonical copies) for RHO and PST-29 (PWN)
compression under pressure, using mace_sio2_style and DFT Pulay pressure correction.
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

MODEL_KEYS = [
    ("DFT (r2SCAN+rVV10)", "dft"),
    ("MACE-SiO2", "sio2"),
    ("DeepMD", "dp"),
    ("MACE-m0", "mp0"),
]


def _prepare_df(df: pd.DataFrame, n_T: int, vol_col: str) -> pd.DataFrame:
    df = df.copy()
    mask_dft = df["Model"] == "DFT (r2SCAN+rVV10)"
    fd = st.framework_density(n_T, df.loc[mask_dft, vol_col])
    df.loc[mask_dft, "Pressure_GPa"] = st.dft_converged_pressure(df.loc[mask_dft, "Pressure_GPa"], fd)
    return df


def plot_combined_2x2(df_rho: pd.DataFrame, df_pwn: pd.DataFrame) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(st.W2 * 0.75, 4.2), sharex="col")
    specs = [
        ("RHO", df_rho, "Rel_Volume", "Delta"),
        ("PWN", df_pwn, "V_V0", "Delta_8MR_A"),
    ]
    for i, (sys_name, df, v_col, d_col) in enumerate(specs):
        for raw_key, st_key in MODEL_KEYS:
            sub = df[df["Model"] == raw_key].dropna(subset=["Pressure_GPa", v_col, d_col]).sort_values("Pressure_GPa")
            if sub.empty:
                continue
            p = sub["Pressure_GPa"].to_numpy()
            st.series(ax[i, 0], p, sub[v_col].to_numpy(), st_key, line=(st_key != "dft"))
            st.series(ax[i, 1], p, sub[d_col].to_numpy(), st_key, line=(st_key != "dft"))
        ax[i, 0].set_ylabel(r"$V/V_0$")
        ax[i, 1].set_ylabel(r"$\Delta$ ($\mathrm{\AA}$)")
        for j in range(2):
            st.panel_label(ax[i, j], "abcd"[2 * i + j])
            ax[i, j].text(0.05, 0.5, sys_name, transform=ax[i, j].transAxes, ha="left", va="center", fontweight="bold")
    for j in range(2):
        ax[1, j].set_xlabel("pressure (GPa)")
    st.legend_top(fig, ax, ["dft", "sio2", "dp", "mp0"])
    st.save(fig, str(FIGURES_DIR / "F05_rho_pwn"))
    plt.close(fig)


def plot_single_panel(df: pd.DataFrame, y_col: str, ylabel: str, stems: list[str], ylim, show_legend: bool) -> None:
    fig, ax = plt.subplots(figsize=(st.W1, 2.6))
    for raw_key, st_key in MODEL_KEYS:
        sub = df[df["Model"] == raw_key].dropna(subset=["Pressure_GPa", y_col]).sort_values("Pressure_GPa")
        if sub.empty:
            continue
        st.series(ax, sub["Pressure_GPa"].to_numpy(), sub[y_col].to_numpy(), st_key, line=(st_key != "dft"))
    ax.set_xlabel("pressure (GPa)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.08, 2.25)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if show_legend:
        ax.legend(loc="lower left", fontsize=7, frameon=False)
    for stem in stems:
        st.save(fig, str(FIGURES_DIR / stem))
    plt.close(fig)


def main() -> None:
    st.use()
    df_rho = _prepare_df(pd.read_csv(DATA_DIR / "T05_RHO" / "T05_RHO_compression_models_vs_dft.tsv", sep="\t"), 48, "Volume_ang3")
    df_pwn = _prepare_df(pd.read_csv(DATA_DIR / "T13_PST29_PWN" / "T13_PWN_compression_models_vs_dft.tsv", sep="\t"), 240, "Volume_A3")

    plot_combined_2x2(df_rho, df_pwn)

    plot_single_panel(df_rho, "Rel_Volume", r"$V/V_0$", ["T_05_RHO_fig4a_relative_volume", "T05_RHO_canonical_volume"], (0.67, 1.02), True)
    plot_single_panel(df_rho, "Delta", r"$\Delta$ ($\mathrm{\AA}$)", ["T_05_RHO_fig4b_delta_8mr", "T05_RHO_canonical_delta"], (-0.12, 3.05), False)
    plot_single_panel(df_pwn, "V_V0", r"$V/V_0$", ["T_13_PWN_fig4c_relative_volume", "T13_PWN_canonical_volume"], (0.67, 1.02), False)
    plot_single_panel(df_pwn, "Delta_8MR_A", r"$\Delta$ ($\mathrm{\AA}$)", ["T_13_PWN_fig4d_delta_8mr", "T13_PWN_canonical_delta"], (-0.10, 2.55), False)
    print("Saved F05_rho_pwn and 4 standalone/canonical RHO & PWN panels.")


if __name__ == "__main__":
    main()
