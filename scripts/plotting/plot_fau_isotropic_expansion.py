#!/usr/bin/env python3
"""
Plot FAU Isotropic MTK thermal expansion (a(T) and V(T)) vs Experiment
using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

DATA_EXP = DATA_DIR / "T01_NTE" / "experimental_FAU_Thermal_expansion.csv"
SIM_DATA_DIR = DATA_DIR / "T01_NTE"
MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def main():
    st.use_esi()
    exp_df = pd.read_csv(DATA_EXP)
    exp_df["V_Rietveld"] = exp_df["a_Rietveld (A)"] ** 3
    exp_df["V_Espacio_Real"] = exp_df["a_Espacio_Real (A)"] ** 3

    model_dfs = {
        raw_key: pd.read_csv(SIM_DATA_DIR / f"fau_isotropic_npt_summary_{raw_key}.tsv", sep="\t")
        for raw_key, _ in MODELS
    }

    # Export statistical comparison tables
    def calc_alpha(temps, vals, ref_val):
        res = linregress(temps, vals)
        return res.slope / ref_val, res.stderr / ref_val, res.rvalue ** 2

    comp_rows = []
    for label, a_col, v_col in [
        ("Exp (Rietveld)", "a_Rietveld (A)", "V_Rietveld"),
        ("Exp (Real Space)", "a_Espacio_Real (A)", "V_Espacio_Real"),
    ]:
        t, a, v = exp_df["Temperatura (K)"].values, exp_df[a_col].values, exp_df[v_col].values
        a300 = float(exp_df.loc[exp_df["Temperatura (K)"] == 300, a_col].values[0])
        v300 = float(exp_df.loc[exp_df["Temperatura (K)"] == 300, v_col].values[0])
        a105 = float(exp_df.loc[exp_df["Temperatura (K)"] == 105, a_col].values[0])
        v105 = float(exp_df.loc[exp_df["Temperatura (K)"] == 105, v_col].values[0])
        aa, saa, r2a = calc_alpha(t, a, a300)
        av, sav, r2v = calc_alpha(t, v, v300)
        comp_rows.append({"Model": label, "a_105K": a105, "a_300K": a300, "V_105K": v105, "V_300K": v300,
                          "alpha_a_1e6": aa * 1e6, "stderr_alpha_a_1e6": saa * 1e6, "R2_a": r2a,
                          "alpha_V_1e5": av * 1e5, "stderr_alpha_V_1e5": sav * 1e5, "alpha_V_div_3_1e6": av / 3.0 * 1e6, "R2_V": r2v})

    for raw_key, _ in MODELS:
        df_m = model_dfs[raw_key]
        t, a, v = df_m["Temperature_K"].values, df_m["Mean_a_ang"].values, df_m["Mean_Volume_ang3"].values
        a300 = float(df_m.loc[df_m["Temperature_K"] == 300, "Mean_a_ang"].values[0])
        v300 = float(df_m.loc[df_m["Temperature_K"] == 300, "Mean_Volume_ang3"].values[0])
        a105 = float(df_m.loc[df_m["Temperature_K"] == 105, "Mean_a_ang"].values[0])
        v105 = float(df_m.loc[df_m["Temperature_K"] == 105, "Mean_Volume_ang3"].values[0])
        aa, saa, r2a = calc_alpha(t, a, a300)
        av, sav, r2v = calc_alpha(t, v, v300)
        comp_rows.append({"Model": raw_key, "a_105K": a105, "a_300K": a300, "V_105K": v105, "V_300K": v300,
                          "alpha_a_1e6": aa * 1e6, "stderr_alpha_a_1e6": saa * 1e6, "R2_a": r2a,
                          "alpha_V_1e5": av * 1e5, "stderr_alpha_V_1e5": sav * 1e5, "alpha_V_div_3_1e6": av / 3.0 * 1e6, "R2_V": r2v})

    pd.DataFrame(comp_rows).to_csv(SIM_DATA_DIR / "T01_FAU_isotropic_thermal_expansion_comparison.tsv", sep="\t", index=False)

    # 1x2 figure (a and V)
    fig, axes = plt.subplots(1, 2, figsize=(st.W_ESI, 2.8), sharex=True)
    handles = []
    for raw_key, st_key in MODELS:
        df_m = model_dfs[raw_key]
        kw = st.style(st_key)
        h = axes[0].errorbar(df_m["Temperature_K"], df_m["Mean_a_ang"], yerr=df_m["Std_a_ang"] / np.sqrt(201), ls="-", lw=1.2, capsize=2, **kw)
        axes[1].errorbar(df_m["Temperature_K"], df_m["Mean_Volume_ang3"], yerr=df_m["Std_Volume_ang3"] / np.sqrt(201), ls="-", lw=1.2, capsize=2, **kw)
        handles.append(h)

    h_r = axes[0].plot(exp_df["Temperatura (K)"], exp_df["a_Rietveld (A)"], "s--", color="black", mfc="white", mec="black", mew=0.8, ms=4.0, lw=1.1, label="Exp. (Rietveld)", zorder=5)[0]
    axes[1].plot(exp_df["Temperatura (K)"], exp_df["V_Rietveld"], "s--", color="black", mfc="white", mec="black", mew=0.8, ms=4.0, lw=1.1, zorder=5)
    h_p = axes[0].plot(exp_df["Temperatura (K)"], exp_df["a_Espacio_Real (A)"], "D:", color="#555555", mfc="white", mec="#555555", mew=0.8, ms=3.8, lw=1.0, label="Exp. (real space)", zorder=5)[0]
    axes[1].plot(exp_df["Temperatura (K)"], exp_df["V_Espacio_Real"], "D:", color="#555555", mfc="white", mec="#555555", mew=0.8, ms=3.8, lw=1.0, zorder=5)
    handles.extend([h_r, h_p])

    axes[0].set_ylabel(r"lattice parameter $a$ ($\mathrm{\AA}$)")
    axes[1].set_ylabel(r"volume $V$ ($\mathrm{\AA}^3$)")
    for idx, ax in enumerate(axes):
        ax.set_xlabel("temperature (K)")
        st.panel_label(ax, "ab"[idx])

    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=0.9)
    for stem in ["T_01_FAU_isotropic_mtk_thermal_expansion", "T_01_FAU_thermal_expansion_under_950K"]:
        st.save(fig, str(FIGURES_DIR / stem))
    plt.close(fig)

    # Single-column volume figure (T_01_FAU_isotropic_mtk_thermal_expansion_vol)
    fig_vol, ax_vol = plt.subplots(figsize=(st.W_ESI, 3.8))
    for raw_key, st_key in MODELS:
        df_m = model_dfs[raw_key]
        kw = st.style(st_key)
        ax_vol.errorbar(df_m["Temperature_K"], df_m["Mean_Volume_ang3"], yerr=df_m["Std_Volume_ang3"] / np.sqrt(201), ls="-", lw=1.2, capsize=2, **kw)
    ax_vol.plot(exp_df["Temperatura (K)"], exp_df["V_Rietveld"], "s--", color="black", mfc="white", mec="black", mew=0.8, ms=4.0, lw=1.1, label="Exp. (Rietveld)", zorder=5)
    ax_vol.plot(exp_df["Temperatura (K)"], exp_df["V_Espacio_Real"], "D:", color="#555555", mfc="white", mec="#555555", mew=0.8, ms=3.8, lw=1.0, label="Exp. (real space)", zorder=5)
    ax_vol.set_xlabel("temperature (K)")
    ax_vol.set_ylabel(r"volume ($\mathrm{\AA}^3$)")
    ax_vol.legend(loc="best", fontsize=6.5)
    st.save(fig_vol, str(FIGURES_DIR / "T_01_FAU_isotropic_mtk_thermal_expansion_vol"))
    plt.close(fig_vol)
    print("Saved FAU isotropic thermal expansion figures (.pdf, .png).")


if __name__ == "__main__":
    main()
