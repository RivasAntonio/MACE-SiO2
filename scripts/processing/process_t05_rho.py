#!/usr/bin/env python3
"""
Process Test 05 (RHO Im-3m -> I-43m transition) for both FIRE+RFO and RFO (DFT-matched fmax).

Reads:
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_05_RHO/
  - raw/dft/RHO/{0.0GPa..2.0GPa}/OUTCAR
  - raw/baselines/structures/RHO_{8MR,IZA_8MR}_indexes.tsv

Writes (to data/T05_RHO/):
  - T05_RHO_{compression,decompression,min_energy}_models_vs_dft.tsv
  - T05_RHO_rfo_dft_{compression,decompression,min_energy}_models_vs_dft.tsv
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase import units
from ase.io import read

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]
PRESSURES = [round(p, 1) for p in np.arange(0.0, 2.05, 0.1)]


def load_8mr_indexes():
    p1 = RAW_DIR / "baselines" / "structures" / "RHO_8MR_indexes.tsv"
    p2 = RAW_DIR / "baselines" / "structures" / "RHO_IZA_8MR_indexes.tsv"
    return (
        pd.read_csv(p1, sep="\t") if p1.exists() else None,
        pd.read_csv(p2, sep="\t") if p2.exists() else None,
    )


def calculate_rho_delta(atoms, df_i3m3, df_iza) -> float:
    syms = atoms.get_chemical_symbols()
    idx_df = df_i3m3 if syms[0] == "Si" else df_iza
    if idx_df is None:
        return np.nan
    deltas = []
    for _, row in idx_df.iterrows():
        i, j, k, l, m, n, o, p_idx = [int(row[col]) for col in idx_df.columns]
        r_im = atoms.get_distance(i, m, mic=True)
        r_ko = atoms.get_distance(k, o, mic=True)
        r_jn = atoms.get_distance(j, n, mic=True)
        r_pl = atoms.get_distance(p_idx, l, mic=True)
        deltas.append(0.5 * max(abs(r_im - r_ko), abs(r_jn - r_pl)))
    return float(np.mean(deltas))


def get_space_group(atoms, symprec: float = 1e-2):
    if not HAS_SPGLIB:
        return "Unknown", 0, "Unknown"
    try:
        cell = (atoms.cell.array, atoms.get_scaled_positions(wrap=True), atoms.get_atomic_numbers())
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if dataset is None:
            return "Unknown", 0, "Unknown"
        num = int(getattr(dataset, "number", 0))
        intl = str(getattr(dataset, "international", "Unknown"))
        return f"{intl} ({num})" if num > 0 else intl, num, intl
    except Exception:
        return "Unknown", 0, "Unknown"


def find_fire_rfo_file(model_dir: Path, branch: str, p_val: float):
    p_str = f"{abs(p_val):.1f}GPa"
    search_dirs = [model_dir / "outputs_optimization" / branch]
    if branch == "compression":
        search_dirs.append(model_dir / "outputs_optimization_a-b")
    elif branch == "decompression":
        search_dirs.append(model_dir / "outputs_optimization_b-a")
    for bdir in search_dirs:
        if not bdir.exists():
            continue
        for c in [
            bdir / f"optimized_{p_str}.cif",
            bdir / f"optimized_{p_str}.xyz",
            bdir / f"optimized_-{p_str}.cif",
            bdir / f"optimized_-{p_str}.xyz",
            bdir / f"optimized_a-b_{p_str}.xyz",
            bdir / f"optimized_b-a_{p_str}.xyz",
            bdir / f"optimized_b-a_-{p_str}.xyz",
        ]:
            if c.exists() and c.stat().st_size > 0:
                return c
    return None


def load_summary_energy_map(model_dir: Path, branch: str) -> dict:
    candidates = [
        model_dir / "outputs_optimization" / branch / f"RHO_{branch}_summary.tsv",
        model_dir / "outputs_optimization" / f"RHO_{branch}_summary.tsv",
        model_dir / f"RHO_{branch}_summary.tsv",
    ]
    energy_map = {}
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            df = pd.read_csv(c, sep="\t")
            for _, r in df.iterrows():
                p_key = round(abs(float(r["Pressure_GPa"])), 1)
                energy_map[p_key] = {
                    "Total_Energy_eV": float(r.get("Total_Energy_eV", np.nan)),
                    "Enthalpy_eV": float(r.get("Enthalpy_eV", np.nan)),
                    "Winning_Branch": str(r.get("Winning_Branch", "")),
                }
            break
    return energy_map


def extract_dft_records(df_i3m3, df_iza) -> pd.DataFrame:
    dft_dir = RAW_DIR / "dft" / "RHO"
    p_dirs = sorted(
        [d for d in dft_dir.glob("*GPa") if d.is_dir()],
        key=lambda d: float(re.findall(r"[\d\.]+", d.name)[0]),
    )
    rows = []
    for p_dir in p_dirs:
        outcar = p_dir / "OUTCAR"
        if not outcar.exists():
            continue
        p_val = float(re.findall(r"[\d\.]+", p_dir.name)[0])
        at = read(str(outcar), format="vasp-out")
        vol = float(at.get_volume())
        a, b, c, alpha, beta, gamma = [float(v) for v in at.cell.cellpar()]
        n_at = len(at)
        n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
        fd_si = (n_si / vol) * 1000.0
        delta = calculate_rho_delta(at, df_i3m3, df_iza)
        sg_label, sg_num, sg_sym = get_space_group(at)
        e_tot = float(at.get_potential_energy())
        h_tot = e_tot + (p_val * units.GPa) * vol
        rows.append(
            {
                "Model": "DFT (r2SCAN+rVV10)",
                "Structure": "RHO",
                "Direction": "reference",
                "Branch": "reference",
                "Pressure_GPa": round(p_val, 2),
                "Pressure_Label": f"{p_val:.1f}GPa",
                "Total_Energy_eV": e_tot,
                "Energy_per_atom_eV": e_tot / n_at,
                "Enthalpy_eV": h_tot,
                "Enthalpy_per_atom_eV": h_tot / n_at,
                "Volume_ang3": vol,
                "Volume_per_atom_ang3": vol / n_at,
                "FD_Si_T_per_1000ang3": fd_si,
                "a_ang": a,
                "b_ang": b,
                "c_ang": c,
                "alpha_deg": alpha,
                "beta_deg": beta,
                "gamma_deg": gamma,
                "Delta": delta,
                "Delta_8MR_ang": delta,
                "Space_Group": sg_label,
                "Space_Group_Number": sg_num,
                "Space_Group_Symbol": sg_sym,
                "Source_File": f"raw/dft/RHO/{p_dir.name}/OUTCAR",
                "Status": "Converged",
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        v0 = float(df[np.isclose(df["Pressure_GPa"], 0.0)].iloc[0]["Volume_ang3"])
        df["Rel_Volume"] = df["Volume_ang3"] / v0
    return df


def add_rel_volume(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    v_rels = []
    for _, row in df.iterrows():
        sub = df[df["Model"] == row["Model"]]
        p0 = sub[np.isclose(sub["Pressure_GPa"], 0.0)]
        v_rels.append(float(row["Volume_ang3"]) / float(p0.iloc[0]["Volume_ang3"]) if not p0.empty else np.nan)
    df["Rel_Volume"] = v_rels
    return df


def build_min_envelope(df_comp: pd.DataFrame, df_decomp: pd.DataFrame) -> pd.DataFrame:
    min_records = []
    for model_name in MODELS:
        sub_c = df_comp[df_comp["Model"] == model_name]
        sub_d = df_decomp[df_decomp["Model"] == model_name]
        for p in PRESSURES:
            row_c = sub_c[np.isclose(sub_c["Pressure_GPa"], p)]
            row_d = sub_d[np.isclose(sub_d["Pressure_GPa"], p)]
            if not row_c.empty and not row_d.empty:
                h_c = float(row_c.iloc[0]["Enthalpy_per_atom_eV"])
                h_d = float(row_d.iloc[0]["Enthalpy_per_atom_eV"])
                if h_c <= h_d:
                    best = row_c.iloc[0].to_dict()
                    best["Winning_Branch"] = "compression"
                else:
                    best = row_d.iloc[0].to_dict()
                    best["Winning_Branch"] = "decompression"
            elif not row_c.empty:
                best = row_c.iloc[0].to_dict()
                best["Winning_Branch"] = "compression"
            elif not row_d.empty:
                best = row_d.iloc[0].to_dict()
                best["Winning_Branch"] = "decompression"
            else:
                continue
            best["Direction"] = "min_energy"
            best["Branch"] = "min_energy"
            min_records.append(best)
    return add_rel_volume(pd.DataFrame(min_records))


def process_fire_rfo(dft_df: pd.DataFrame, df_i3m3, df_iza, out_dir: Path):
    comp_rows, decomp_rows = [], []
    for model_name in MODELS:
        mdir = RAW_DIR / "mlff_runs" / model_name / "Test_05_RHO"
        for branch, target in [("compression", comp_rows), ("decompression", decomp_rows)]:
            emap = load_summary_energy_map(mdir, branch)
            for p in PRESSURES:
                f = find_fire_rfo_file(mdir, branch, p)
                if f is None:
                    continue
                at = read(str(f))
                vol = float(at.get_volume())
                a, b, c, alpha, beta, gamma = [float(v) for v in at.cell.cellpar()]
                n_at = len(at)
                n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
                delta = calculate_rho_delta(at, df_i3m3, df_iza)
                sg_label, sg_num, sg_sym = get_space_group(at)
                e_tot = emap.get(p, {}).get("Total_Energy_eV", np.nan)
                if np.isnan(e_tot):
                    try:
                        e_tot = float(at.get_potential_energy())
                    except Exception:
                        e_tot = np.nan
                h_tot = emap.get(p, {}).get("Enthalpy_eV", np.nan)
                if np.isnan(h_tot) and not np.isnan(e_tot):
                    h_tot = e_tot + (p * units.GPa) * vol
                target.append(
                    {
                        "Model": model_name,
                        "Structure": "RHO",
                        "Direction": branch,
                        "Branch": branch,
                        "Pressure_GPa": round(p, 2),
                        "Pressure_Label": f"{p:.1f}GPa",
                        "Total_Energy_eV": e_tot,
                        "Energy_per_atom_eV": e_tot / n_at if not np.isnan(e_tot) else np.nan,
                        "Enthalpy_eV": h_tot,
                        "Enthalpy_per_atom_eV": h_tot / n_at if not np.isnan(h_tot) else np.nan,
                        "Volume_ang3": vol,
                        "Volume_per_atom_ang3": vol / n_at,
                        "FD_Si_T_per_1000ang3": (n_si / vol) * 1000.0,
                        "a_ang": a,
                        "b_ang": b,
                        "c_ang": c,
                        "alpha_deg": alpha,
                        "beta_deg": beta,
                        "gamma_deg": gamma,
                        "Delta": delta,
                        "Delta_8MR_ang": delta,
                        "Space_Group": sg_label,
                        "Space_Group_Number": sg_num,
                        "Space_Group_Symbol": sg_sym,
                        "Source_File": str(f.relative_to(RAW_DIR.parent)),
                        "Status": "Converged",
                    }
                )
    df_comp = add_rel_volume(pd.DataFrame(comp_rows))
    df_decomp = add_rel_volume(pd.DataFrame(decomp_rows))
    df_min = build_min_envelope(df_comp, df_decomp)

    pd.concat([dft_df, df_comp], ignore_index=True).to_csv(
        out_dir / "T05_RHO_compression_models_vs_dft.tsv", sep="\t", index=False
    )
    pd.concat([dft_df, df_decomp], ignore_index=True).to_csv(
        out_dir / "T05_RHO_decompression_models_vs_dft.tsv", sep="\t", index=False
    )
    pd.concat([dft_df, df_min], ignore_index=True).to_csv(
        out_dir / "T05_RHO_min_energy_models_vs_dft.tsv", sep="\t", index=False
    )
    print(f"Wrote T05_RHO_{{compression,decompression,min_energy}}_models_vs_dft.tsv")


def process_rfo_dft(dft_df: pd.DataFrame, df_i3m3, df_iza, out_dir: Path):
    comp_rows, decomp_rows = [], []
    for model_name in MODELS:
        rfo_dir = RAW_DIR / "mlff_runs" / model_name / "Test_05_RHO" / "outputs_rfo_dft"
        for branch, target in [("compression", comp_rows), ("decompression", decomp_rows)]:
            b_dir = rfo_dir / branch
            sum_p = b_dir / f"RHO_{branch}_summary.tsv"
            df_sum = pd.read_csv(sum_p, sep="\t") if sum_p.exists() and sum_p.stat().st_size > 0 else pd.DataFrame()
            for p in PRESSURES:
                p_str = f"{abs(p):.1f}GPa"
                f = None
                for c in [b_dir / f"optimized_{p_str}.cif", b_dir / f"optimized_{p_str}.xyz", b_dir / f"optimized_-{p_str}.cif"]:
                    if c.exists() and c.stat().st_size > 0:
                        f = c
                        break
                if f is None:
                    continue
                at = read(str(f))
                vol = float(at.get_volume())
                a, b, c, alpha, beta, gamma = [float(v) for v in at.cell.cellpar()]
                n_at = len(at)
                n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
                delta = calculate_rho_delta(at, df_i3m3, df_iza)
                sg_label, sg_num, sg_sym = get_space_group(at)
                e_tot = h_tot = fmax = target_fmax = stress_dev = delta_p = np.nan
                n_steps = np.nan
                if not df_sum.empty:
                    row_m = df_sum[np.isclose(df_sum["Pressure_GPa"], p)]
                    if not row_m.empty:
                        r = row_m.iloc[0]
                        e_tot = float(r.get("Total_Energy_eV", r.get("Energy_eV", np.nan)))
                        h_tot = float(r.get("Enthalpy_eV", np.nan))
                        fmax = float(r.get("Max_Atomic_Force_eV_per_ang", np.nan))
                        target_fmax = float(r.get("Target_DFT_fmax_eV_per_ang", np.nan))
                        stress_dev = float(r.get("Max_Stress_Deviation_bar", np.nan))
                        delta_p = float(r.get("Delta_P_hydrostatic_bar", np.nan))
                        n_steps = int(r.get("Number_of_RFO_steps", 0))
                if np.isnan(h_tot) and not np.isnan(e_tot):
                    h_tot = e_tot + (p * units.GPa) * vol
                target.append(
                    {
                        "Model": model_name,
                        "Structure": "RHO",
                        "Direction": branch,
                        "Branch": branch,
                        "Convergence_Protocol": "RFO (DFT-matched fmax)",
                        "Pressure_GPa": round(p, 2),
                        "Pressure_Label": f"{p:.1f}GPa",
                        "Total_Energy_eV": e_tot,
                        "Energy_per_atom_eV": e_tot / n_at if not np.isnan(e_tot) else np.nan,
                        "Enthalpy_eV": h_tot,
                        "Enthalpy_per_atom_eV": h_tot / n_at if not np.isnan(h_tot) else np.nan,
                        "Volume_ang3": vol,
                        "Volume_per_atom_ang3": vol / n_at,
                        "FD_Si_T_per_1000ang3": (n_si / vol) * 1000.0,
                        "a_ang": a,
                        "b_ang": b,
                        "c_ang": c,
                        "alpha_deg": alpha,
                        "beta_deg": beta,
                        "gamma_deg": gamma,
                        "Delta": delta,
                        "Delta_8MR_ang": delta,
                        "Space_Group": sg_label,
                        "Space_Group_Number": sg_num,
                        "Space_Group_Symbol": sg_sym,
                        "Max_Atomic_Force_eV_per_ang": fmax,
                        "Target_DFT_fmax_eV_per_ang": target_fmax,
                        "Max_Stress_Deviation_bar": stress_dev,
                        "Delta_P_hydrostatic_bar": delta_p,
                        "Number_of_RFO_steps": n_steps,
                        "Source_File": str(f.relative_to(RAW_DIR.parent)),
                        "Status": "Converged",
                    }
                )
    df_comp = add_rel_volume(pd.DataFrame(comp_rows))
    df_decomp = add_rel_volume(pd.DataFrame(decomp_rows))
    df_min = build_min_envelope(df_comp, df_decomp)

    pd.concat([dft_df, df_comp], ignore_index=True).to_csv(
        out_dir / "T05_RHO_rfo_dft_compression_models_vs_dft.tsv", sep="\t", index=False
    )
    pd.concat([dft_df, df_decomp], ignore_index=True).to_csv(
        out_dir / "T05_RHO_rfo_dft_decompression_models_vs_dft.tsv", sep="\t", index=False
    )
    pd.concat([dft_df, df_min], ignore_index=True).to_csv(
        out_dir / "T05_RHO_rfo_dft_min_energy_models_vs_dft.tsv", sep="\t", index=False
    )
    print(f"Wrote T05_RHO_rfo_dft_{{compression,decompression,min_energy}}_models_vs_dft.tsv")


def main():
    out_dir = DATA_DIR / "T05_RHO"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_i3m3, df_iza = load_8mr_indexes()
    dft_df = extract_dft_records(df_i3m3, df_iza)
    process_fire_rfo(dft_df, df_i3m3, df_iza, out_dir)
    process_rfo_dft(dft_df, df_i3m3, df_iza, out_dir)


if __name__ == "__main__":
    main()
