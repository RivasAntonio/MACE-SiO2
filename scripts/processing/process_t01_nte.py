#!/usr/bin/env python3
"""
Process Test 01 Negative Thermal Expansion (NTE) trajectories (CHA, LTA, FAU IsotropicMTK).

Reads:
  - raw/mlff_runs/{DeepMD,MACE-SiO2,MACE-m0}/Test_01_Thermal_Expansion/CHA/outputs_thermal_expansion/prod_*K.traj
  - raw/mlff_runs/{DeepMD,MACE-SiO2,MACE-m0}/Test_01_Thermal_Expansion/LTA/outputs_thermal_expansion/prod_*K.traj
  - raw/mlff_runs/{DeepMD,MACE-SiO2,MACE-m0}/Test_01_Thermal_Expansion/FAU_IsotropicMTK/outputs/prod_*K.traj
  - data/T01_NTE/experimental_FAU_Thermal_expansion.csv (curated experimental ref)

Writes (to data/T01_NTE/):
  - simulated_CHA_cell.tsv
  - simulated_LTA_cell.tsv
  - fau_isotropic_npt_summary_{MACE-SiO2,DeepMD,MACE-m0}.tsv
  - T01_FAU_isotropic_point_by_point_comparison.tsv
  - T01_FAU_isotropic_thermal_expansion_comparison.tsv
"""

import re
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from scipy.stats import linregress

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

MODELS_ORDER = ["DeepMD", "MACE-SiO2", "MACE-m0"]


def _temp_from_name(path: Path) -> float:
    m = re.search(r"prod_([0-9]+(?:\.[0-9]+)?)K\.traj$", path.name)
    return float(m.group(1)) if m else np.nan


def process_cell_trajs(zeolite: str, rel_subpath: str) -> pd.DataFrame:
    rows = []
    for model in MODELS_ORDER:
        t_dir = RAW_DIR / "mlff_runs" / model / "Test_01_Thermal_Expansion" / zeolite / rel_subpath
        traj_files = sorted(t_dir.glob("prod_*K.traj"), key=_temp_from_name)
        for tf in traj_files:
            T_K = _temp_from_name(tf)
            frames = ase.io.read(str(tf), index=":")
            cells = np.array([a.get_cell().lengths() for a in frames])
            vols = np.array([a.get_volume() for a in frames])
            n = len(frames)
            a_m, b_m, c_m = cells.mean(axis=0)
            a_s, b_s, c_s = cells.std(axis=0, ddof=1)
            v_m, v_s = float(vols.mean()), float(vols.std(ddof=1))
            rows.append(
                {
                    "model": model,
                    "traj_file": tf.name,
                    "T(K)": T_K,
                    "a(A)": float(a_m),
                    "b(A)": float(b_m),
                    "c(A)": float(c_m),
                    "Volume(A^3)": v_m,
                    "a_std": float(a_s),
                    "b_std": float(b_s),
                    "c_std": float(c_s),
                    "V_std": v_s,
                    "a_sem": float(a_s / np.sqrt(n)),
                    "b_sem": float(b_s / np.sqrt(n)),
                    "c_sem": float(c_s / np.sqrt(n)),
                    "V_sem": float(v_s / np.sqrt(n)),
                    "n_frames": n,
                }
            )
    return pd.DataFrame(rows)


def process_fau_isotropic(out_dir: Path):
    model_dfs = {}
    for model in ["MACE-SiO2", "DeepMD", "MACE-m0"]:
        t_dir = RAW_DIR / "mlff_runs" / model / "Test_01_Thermal_Expansion" / "FAU_IsotropicMTK" / "outputs"
        traj_files = sorted(t_dir.glob("prod_*K.traj"), key=_temp_from_name)
        rows = []
        for tf in traj_files:
            T_K = _temp_from_name(tf)
            frames = ase.io.read(str(tf), index=":")
            vols = np.array([a.get_volume() for a in frames])
            a_vals = np.cbrt(vols)
            rows.append(
                {
                    "Temperature_K": T_K,
                    "Mean_Volume_ang3": float(vols.mean()),
                    "Std_Volume_ang3": float(vols.std(ddof=1)),
                    "Mean_a_ang": float(a_vals.mean()),
                    "Std_a_ang": float(a_vals.std(ddof=1)),
                }
            )
        df_m = pd.DataFrame(rows).sort_values("Temperature_K").reset_index(drop=True)
        df_m.to_csv(out_dir / f"fau_isotropic_npt_summary_{model}.tsv", sep="\t", index=False)
        model_dfs[model] = df_m
        print(f"Wrote fau_isotropic_npt_summary_{model}.tsv ({len(df_m)} temperatures)")

    exp_csv = out_dir / "experimental_FAU_Thermal_expansion.csv"
    if not exp_csv.exists():
        print(f"Note: {exp_csv} not found; skipping FAU comparison tables.")
        return

    exp_df = pd.read_csv(exp_csv)
    if "Temperatura (K)" in exp_df.columns and "T (K)" not in exp_df.columns:
        exp_df = exp_df.rename(columns={"Temperatura (K)": "T (K)"})
    exp_df["V_Rietveld"] = exp_df["a_Rietveld (A)"] ** 3
    exp_df["V_Espacio_Real"] = exp_df["a_Espacio_Real (A)"] ** 3

    def calc_alpha(temps, vals, ref_val):
        res = linregress(temps, vals)
        return res.slope / ref_val, res.stderr / ref_val, res.rvalue ** 2

    comp_rows = []
    for label, a_col, v_col in [
        ("Exp (Rietveld)", "a_Rietveld (A)", "V_Rietveld"),
        ("Exp (Real Space)", "a_Espacio_Real (A)", "V_Espacio_Real"),
    ]:
        t = exp_df["T (K)"].values
        a = exp_df[a_col].values
        v = exp_df[v_col].values
        a300 = float(exp_df.loc[exp_df["T (K)"] == 300, a_col].values[0])
        v300 = float(exp_df.loc[exp_df["T (K)"] == 300, v_col].values[0])
        a105 = float(exp_df.loc[exp_df["T (K)"] == 105, a_col].values[0])
        v105 = float(exp_df.loc[exp_df["T (K)"] == 105, v_col].values[0])
        aa, saa, r2a = calc_alpha(t, a, a300)
        av, sav, r2v = calc_alpha(t, v, v300)
        comp_rows.append(
            {
                "Model": label,
                "a_105K": a105,
                "a_300K": a300,
                "V_105K": v105,
                "V_300K": v300,
                "alpha_a_1e6": aa * 1e6,
                "stderr_alpha_a_1e6": saa * 1e6,
                "R2_a": r2a,
                "alpha_V_1e5": av * 1e5,
                "stderr_alpha_V_1e5": sav * 1e5,
                "alpha_V_div_3_1e6": (av / 3.0) * 1e6,
                "R2_V": r2v,
            }
        )

    for m_name in ["MACE-SiO2", "DeepMD", "MACE-m0"]:
        df_m = model_dfs[m_name]
        t = df_m["Temperature_K"].values
        a = df_m["Mean_a_ang"].values
        v = df_m["Mean_Volume_ang3"].values
        a300 = float(df_m.loc[df_m["Temperature_K"] == 300.0, "Mean_a_ang"].values[0])
        v300 = float(df_m.loc[df_m["Temperature_K"] == 300.0, "Mean_Volume_ang3"].values[0])
        a105 = float(df_m.loc[df_m["Temperature_K"] == 105.0, "Mean_a_ang"].values[0])
        v105 = float(df_m.loc[df_m["Temperature_K"] == 105.0, "Mean_Volume_ang3"].values[0])
        aa, saa, r2a = calc_alpha(t, a, a300)
        av, sav, r2v = calc_alpha(t, v, v300)
        comp_rows.append(
            {
                "Model": m_name,
                "a_105K": a105,
                "a_300K": a300,
                "V_105K": v105,
                "V_300K": v300,
                "alpha_a_1e6": aa * 1e6,
                "stderr_alpha_a_1e6": saa * 1e6,
                "R2_a": r2a,
                "alpha_V_1e5": av * 1e5,
                "stderr_alpha_V_1e5": sav * 1e5,
                "alpha_V_div_3_1e6": (av / 3.0) * 1e6,
                "R2_V": r2v,
            }
        )

    pd.DataFrame(comp_rows).to_csv(out_dir / "T01_FAU_isotropic_thermal_expansion_comparison.tsv", sep="\t", index=False)

    pt_rows = []
    for _, er in exp_df.iterrows():
        tk = float(er["T (K)"])
        row_d = {
            "T_K": tk,
            "Exp_Rietveld_a": er["a_Rietveld (A)"],
            "Exp_Real_a": er["a_Espacio_Real (A)"],
            "Exp_Rietveld_V": er["V_Rietveld"],
            "Exp_Real_V": er["V_Espacio_Real"],
        }
        for m_name in ["MACE-SiO2", "DeepMD", "MACE-m0"]:
            sub = model_dfs[m_name][model_dfs[m_name]["Temperature_K"] == tk]
            if not sub.empty:
                ma = float(sub["Mean_a_ang"].values[0])
                mv = float(sub["Mean_Volume_ang3"].values[0])
                row_d[f"{m_name}_a"] = ma
                row_d[f"{m_name}_a_std"] = float(sub["Std_a_ang"].values[0])
                row_d[f"{m_name}_a_err_pct"] = (ma - er["a_Rietveld (A)"]) / er["a_Rietveld (A)"] * 100.0
                row_d[f"{m_name}_V"] = mv
                row_d[f"{m_name}_V_std"] = float(sub["Std_Volume_ang3"].values[0])
                row_d[f"{m_name}_V_err_pct"] = (mv - er["V_Rietveld"]) / er["V_Rietveld"] * 100.0
        pt_rows.append(row_d)

    pd.DataFrame(pt_rows).to_csv(out_dir / "T01_FAU_isotropic_point_by_point_comparison.tsv", sep="\t", index=False)
    print("Wrote T01_FAU_isotropic_{thermal_expansion,point_by_point}_comparison.tsv")


def main():
    out_dir = DATA_DIR / "T01_NTE"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_cha = process_cell_trajs("CHA", "outputs_thermal_expansion")
    df_cha.to_csv(out_dir / "simulated_CHA_cell.tsv", sep="\t", index=False)
    print(f"Wrote simulated_CHA_cell.tsv ({len(df_cha)} rows)")

    df_lta = process_cell_trajs("LTA", "outputs_thermal_expansion")
    df_lta.to_csv(out_dir / "simulated_LTA_cell.tsv", sep="\t", index=False)
    print(f"Wrote simulated_LTA_cell.tsv ({len(df_lta)} rows)")

    process_fau_isotropic(out_dir)


if __name__ == "__main__":
    main()
