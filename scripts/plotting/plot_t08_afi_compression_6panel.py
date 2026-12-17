#!/usr/bin/env python3
"""
Test 08: AFI Compression & Decompression 6-panel analysis and EOS summary
using mace_sio2_style and DFT Pulay pressure correction.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

AFI_DATA = DATA_DIR / "T08_T12_AFI"
EXP_PATH = AFI_DATA / "T08_experimental_AFI_compression.tsv"
DFT_PATH = AFI_DATA / "dft_afi_r2scan_pressure_summary.tsv"
MLFF_MODELS = [("MACE-SiO2", "sio2"), ("DeepMD", "dp"), ("MACE-m0", "mp0")]


def birch_murnaghan_bm2_p(v, v0, k0):
    eta = (v0 / v) ** (2.0 / 3.0)
    return 1.5 * k0 * (eta ** 3.5 - eta ** 2.5)


def birch_murnaghan_bm3_p(v, v0, k0, kp):
    eta = (v0 / v) ** (2.0 / 3.0)
    return 1.5 * k0 * (eta ** 3.5 - eta ** 2.5) * (1.0 + 0.75 * (kp - 4.0) * (eta - 1.0))


def linear_p(v, v0, k0):
    return k0 * (1.0 - v / v0)


def fit_eos_all(volumes, pressures):
    v0_init = float(volumes[0])
    fits = {}
    for name, fn, p0 in [
        ("BM2 (K0'=4.0)", birch_murnaghan_bm2_p, [v0_init, 25.0]),
        ("BM3", birch_murnaghan_bm3_p, [v0_init, 25.0, 4.0]),
        ("Linear", linear_p, [v0_init, 25.0]),
    ]:
        try:
            popt, pcov = curve_fit(fn, volumes, pressures, p0=p0, maxfev=10000)
            perr = np.sqrt(np.diag(pcov))
            pred = fn(volumes, *popt)
            r2 = 1.0 - np.sum((pressures - pred) ** 2) / np.sum((pressures - np.mean(pressures)) ** 2)
            rmse = float(np.sqrt(np.mean((pressures - pred) ** 2)))
            fits[name] = {
                "V0": float(popt[0]), "V0_err": float(perr[0]),
                "K0": float(popt[1]), "K0_err": float(perr[1]),
                "K0_prime": float(popt[2]) if len(popt) > 2 else (4.0 if "BM2" in name else 0.0),
                "K0_prime_err": float(perr[2]) if len(perr) > 2 else 0.0,
                "R2": float(r2), "RMSE": rmse,
            }
        except Exception:
            pass
    return fits


def main():
    st.use_esi()
    df_exp = pd.read_csv(EXP_PATH, sep="\t").dropna(subset=["Pressure_GPa"])
    v0_exp = df_exp.loc[df_exp["Pressure_GPa"] == 0.0, "V_ang3"].iloc[0]
    df_exp["V_over_V0"] = df_exp["V_ang3"] / v0_exp

    df_dft = pd.read_csv(DFT_PATH, sep="\t") if DFT_PATH.exists() else None
    if df_dft is not None:
        df_dft["diff_ab"] = np.abs(df_dft["a_unit"] - df_dft["b_unit"])
        df_dft["P_plot"] = st.dft_converged_pressure(df_dft["Pressure_GPa"], st.framework_density(24, df_dft["Volume_unit_A3"]))
        df_dft = df_dft.sort_values("P_plot")

    sim_data = {}
    lowest_energy_data = {}
    for raw_key, _ in MLFF_MODELS:
        summary_file = AFI_DATA / f"AFI_fire_rfo_summary_{raw_key}.tsv"
        if not summary_file.exists():
            continue
        df_m = pd.read_csv(summary_file, sep="\t")
        df_m["diff_ab"] = np.abs(df_m["a_ang"] - df_m["b_ang"])
        v0_m = df_m.loc[(df_m["Direction"] == "compression") & (df_m["Pressure_GPa"] == 0.0), "Volume_ang3"].iloc[0]
        e0_m = df_m.loc[(df_m["Direction"] == "compression") & (df_m["Pressure_GPa"] == 0.0), "Energy_per_atom_eV"].iloc[0]
        df_m["V_over_V0"] = df_m["Volume_ang3"] / v0_m
        df_m["Delta_E_per_atom_meV"] = (df_m["Energy_per_atom_eV"] - e0_m) * 1000.0
        sim_data[raw_key] = df_m
        min_rows = [df_m[df_m["Pressure_GPa"] == p].loc[df_m[df_m["Pressure_GPa"] == p]["Energy_eV"].idxmin()].copy() for p in sorted(df_m["Pressure_GPa"].unique())]
        lowest_energy_data[raw_key] = pd.DataFrame(min_rows)

    eos_rows = []
    exp_fits = fit_eos_all(df_exp["V_ang3"].values, df_exp["Pressure_GPa"].values)
    for ft, d in exp_fits.items():
        eos_rows.append({"Model": "Experiment (XRD)", "Trajectory": "Compression", "Fit_Type": ft, "V0_ang3": d["V0"], "V0_err": d["V0_err"], "K0_GPa": d["K0"], "K0_err": d["K0_err"], "K0_prime": d["K0_prime"], "K0_prime_err": d["K0_prime_err"], "R2": d["R2"], "RMSE_GPa": d["RMSE"]})
    dft_fits = {}
    if df_dft is not None:
        dft_fits = fit_eos_all(df_dft["Volume_unit_A3"].values, df_dft["P_plot"].values)
        for ft, d in dft_fits.items():
            eos_rows.append({"Model": "DFT (r2SCAN+rVV10)", "Trajectory": "Compression", "Fit_Type": ft, "V0_ang3": d["V0"], "V0_err": d["V0_err"], "K0_GPa": d["K0"], "K0_err": d["K0_err"], "K0_prime": d["K0_prime"], "K0_prime_err": d["K0_prime_err"], "R2": d["R2"], "RMSE_GPa": d["RMSE"]})
    for raw_key, _ in MLFF_MODELS:
        if raw_key in lowest_energy_data:
            df_min = lowest_energy_data[raw_key]
            for ft, d in fit_eos_all(df_min["Volume_ang3"].values, df_min["Pressure_GPa"].values).items():
                eos_rows.append({"Model": raw_key, "Trajectory": "Lowest Energy", "Fit_Type": ft, "V0_ang3": d["V0"], "V0_err": d["V0_err"], "K0_GPa": d["K0"], "K0_err": d["K0_err"], "K0_prime": d["K0_prime"], "K0_prime_err": d["K0_prime_err"], "R2": d["R2"], "RMSE_GPa": d["RMSE"]})
    pd.DataFrame(eos_rows).to_csv(AFI_DATA / "T08_AFI_bulk_modulus_summary.tsv", sep="\t", index=False)

    # 6-Panel Publication Figure
    fig, axes = plt.subplots(2, 3, figsize=(st.W_ESI, 4.9))
    ax_a, ax_b, ax_c = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_d, ax_e, ax_f = axes[1, 0], axes[1, 1], axes[1, 2]

    # (a) V(P)
    ax_a.plot(df_exp["Pressure_GPa"], df_exp["V_ang3"], "s", color="#444444", markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=0.8, ms=4.0, label="Exp. (XRD)", zorder=6)
    if df_dft is not None:
        st.series(ax_a, df_dft["P_plot"], df_dft["Volume_unit_A3"], "dft", line=False)
    for raw_key, st_key in MLFF_MODELS:
        df_m = sim_data[raw_key]
        col = st.MODELS[st_key]["color"]
        disp = st.MODELS[st_key]["label"]
        c_df, d_df = df_m[df_m["Direction"] == "compression"], df_m[df_m["Direction"] == "decompression"]
        st.series(ax_a, c_df["Pressure_GPa"], c_df["Volume_ang3"], st_key, line=True, label=f"{disp} (comp.)")
        ax_a.plot(d_df["Pressure_GPa"], d_df["Volume_ang3"], ":", color=col, marker=st.MODELS[st_key]["marker"], mfc="white", mec=col, mew=0.8, ms=3.8, label=f"{disp} (decomp.)")
    ax_a.set_xlabel("pressure (GPa)")
    ax_a.set_ylabel(r"volume $V$ ($\mathrm{\AA}^3$)")
    ax_a.legend(fontsize=5.3, loc="upper right", ncol=1)

    # (b) V/V0(P)
    ax_b.plot(df_exp["Pressure_GPa"], df_exp["V_over_V0"], "s", color="#444444", mfc="white", mec="#444444", mew=0.8, ms=4.0, label="Exp.", zorder=6)
    if df_dft is not None:
        st.series(ax_b, df_dft["P_plot"], df_dft["V_over_V0"], "dft", line=False)
    for raw_key, st_key in MLFF_MODELS:
        df_min = lowest_energy_data[raw_key]
        st.series(ax_b, df_min["Pressure_GPa"], df_min["V_over_V0"], st_key, line=True)
    ax_b.set_xlabel("pressure (GPa)")
    ax_b.set_ylabel(r"$V / V_0$")
    ax_b.legend(fontsize=5.8, loc="upper right")

    # (c) a(P) and c(P)
    ax_c.plot(df_exp["Pressure_GPa"], df_exp["a_ang"], "^", color="#444444", mfc="white", mec="#444444", mew=0.8, ms=4.0, label="Exp. $a$", zorder=6)
    ax_c.plot(df_exp["Pressure_GPa"], df_exp["c_ang"], "v", color="#444444", mfc="white", mec="#444444", mew=0.8, ms=4.0, label="Exp. $c$", zorder=6)
    if df_dft is not None:
        ax_c.plot(df_dft["P_plot"], df_dft["a_unit"], "^", color="black", mfc="white", mec="black", mew=0.8, ms=4.0, label="DFT $a$")
        ax_c.plot(df_dft["P_plot"], df_dft["c_unit"], "v", color="black", mfc="white", mec="black", mew=0.8, ms=4.0, label="DFT $c$")
    for raw_key, st_key in MLFF_MODELS:
        df_min = lowest_energy_data[raw_key]
        col = st.MODELS[st_key]["color"]
        disp = st.MODELS[st_key]["label"]
        ax_c.plot(df_min["Pressure_GPa"], df_min["a_ang"], "-", color=col, lw=1.2, label=f"{disp} $a$")
        ax_c.plot(df_min["Pressure_GPa"], df_min["c_ang"], "--", color=col, lw=1.2, label=f"{disp} $c$")
    ax_c.set_xlabel("pressure (GPa)")
    ax_c.set_ylabel(r"lattice parameter ($\mathrm{\AA}$)")
    ax_c.legend(fontsize=5.3, loc="center right", ncol=2, columnspacing=0.6)

    # (d) Delta E(P)
    if df_dft is not None:
        st.series(ax_d, df_dft["P_plot"], df_dft["Delta_E_per_atom_meV"], "dft", line=False)
    for raw_key, st_key in MLFF_MODELS:
        df_m = sim_data[raw_key]
        col = st.MODELS[st_key]["color"]
        disp = st.MODELS[st_key]["label"]
        c_df, d_df = df_m[df_m["Direction"] == "compression"], df_m[df_m["Direction"] == "decompression"]
        st.series(ax_d, c_df["Pressure_GPa"], c_df["Delta_E_per_atom_meV"], st_key, line=True, label=f"{disp} (comp.)")
        ax_d.plot(d_df["Pressure_GPa"], d_df["Delta_E_per_atom_meV"], ":", color=col, marker=st.MODELS[st_key]["marker"], mfc="white", mec=col, mew=0.8, ms=3.8, label=f"{disp} (decomp.)")
    ax_d.set_xlabel("pressure (GPa)")
    ax_d.set_ylabel(r"$\Delta E$ vs. 0 GPa (meV/atom)")
    ax_d.legend(fontsize=5.3, loc="upper left")

    # (e) |a - b|
    ax_e.axhline(0, color="0.55", ls="--", lw=0.8)
    if df_dft is not None:
        st.series(ax_e, df_dft["P_plot"], df_dft["diff_ab"], "dft", line=False)
    for raw_key, st_key in MLFF_MODELS:
        df_m = sim_data[raw_key]
        col = st.MODELS[st_key]["color"]
        disp = st.MODELS[st_key]["label"]
        c_df, d_df = df_m[df_m["Direction"] == "compression"], df_m[df_m["Direction"] == "decompression"]
        st.series(ax_e, c_df["Pressure_GPa"], c_df["diff_ab"], st_key, line=True, label=f"{disp} (comp.)")
        ax_e.plot(d_df["Pressure_GPa"], d_df["diff_ab"], ":", color=col, marker=st.MODELS[st_key]["marker"], mfc="white", mec=col, mew=0.8, ms=3.8, label=f"{disp} (decomp.)")
    ax_e.set_xlabel("pressure (GPa)")
    ax_e.set_ylabel(r"$|a - b|$ ($\mathrm{\AA}$)")
    ax_e.legend(fontsize=5.3, loc="upper left")

    # (f) BM2 EOS
    v_dense = np.linspace(1150, 1420, 200)
    if "BM2 (K0'=4.0)" in exp_fits:
        v0_e, k0_e = exp_fits["BM2 (K0'=4.0)"]["V0"], exp_fits["BM2 (K0'=4.0)"]["K0"]
        ax_f.plot(v_dense, birch_murnaghan_bm2_p(v_dense, v0_e, k0_e), "-", color="#444444", lw=1.2, label=f"Exp. ($K_0={k0_e:.1f}$ GPa)")
        ax_f.plot(df_exp["V_ang3"], df_exp["Pressure_GPa"], "s", color="#444444", mfc="white", mec="#444444", mew=0.8, ms=3.5)
    if df_dft is not None and "BM2 (K0'=4.0)" in dft_fits:
        v0_d, k0_d = dft_fits["BM2 (K0'=4.0)"]["V0"], dft_fits["BM2 (K0'=4.0)"]["K0"]
        ax_f.plot(v_dense, birch_murnaghan_bm2_p(v_dense, v0_d, k0_d), "--", color="black", lw=1.2, label=f"DFT ($K_0={k0_d:.1f}$ GPa)")
        st.series(ax_f, df_dft["Volume_unit_A3"], df_dft["P_plot"], "dft", line=False, label=None)
    for raw_key, st_key in MLFF_MODELS:
        df_min = lowest_energy_data[raw_key]
        m_fits = fit_eos_all(df_min["Volume_ang3"].values, df_min["Pressure_GPa"].values)
        if "BM2 (K0'=4.0)" in m_fits:
            v0_m, k0_m = m_fits["BM2 (K0'=4.0)"]["V0"], m_fits["BM2 (K0'=4.0)"]["K0"]
            col = st.MODELS[st_key]["color"]
            disp = st.MODELS[st_key]["label"]
            ax_f.plot(v_dense, birch_murnaghan_bm2_p(v_dense, v0_m, k0_m), "-", color=col, lw=1.2, label=f"{disp} ($K_0={k0_m:.1f}$ GPa)")
            st.series(ax_f, df_min["Volume_ang3"], df_min["Pressure_GPa"], st_key, line=False, label=None)
    ax_f.set_xlabel(r"volume $V$ ($\mathrm{\AA}^3$)")
    ax_f.set_ylabel("pressure (GPa)")
    ax_f.set_xlim(1180, 1420)
    ax_f.set_ylim(-0.2, 5.5)
    ax_f.legend(fontsize=5.5, loc="upper right")

    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcdef"[idx])

    st.save(fig, str(FIGURES_DIR / "T08_AFI_compression_decompression_6panel"))
    plt.close(fig)
    print("Saved T08_AFI_compression_decompression_6panel.{pdf,png}")


if __name__ == "__main__":
    main()
