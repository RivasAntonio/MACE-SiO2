#!/usr/bin/env python3
"""
Process Test 10 JU-87 (3MR) pressure benchmark (-0.40 to +1.50 GPa).

Reads:
  - raw/dft/JU87/{negat_00.40GPa,negat_00.20GPa,posit_00.00GPa,posit_01.00GPa,posit_01.50GPa}/SIMU_final/{CONTCAR,OUTCAR}
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_10_JU_Pressure/outputs_optimization/

Writes (to data/T10_JU87/):
  - dft_reference_summary.tsv
  - ju87_models_vs_dft_comparison.tsv
  - ju87_models_vs_dft_comparison.csv
  - ju87_cell_parameters_nlc_comparison.csv
"""

import sys
from pathlib import Path

import ase.io
from ase.geometry import find_mic
import numpy as np
import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

_PROC_DIR = Path(__file__).resolve().parent
if str(_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(_PROC_DIR))
import ring_distorsion as rd

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

PRESSURES = [
    ("negat_00.40GPa", -0.4),
    ("negat_00.20GPa", -0.2),
    ("posit_00.00GPa", 0.0),
    ("posit_01.00GPa", 1.0),
    ("posit_01.50GPa", 1.5),
]
MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]


def get_sg(atoms):
    if not HAS_SPGLIB:
        return "Unknown", 0
    try:
        ds = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers()),
            symprec=1e-2,
        )
        if ds is None:
            return "Unknown", 0
        num = int(getattr(ds, "number", 0))
        intl = getattr(ds, "international", "Unknown")
        return f"{intl} ({num})" if num > 0 else intl, num
    except Exception:
        return "Unknown", 0


def get_3mr_stats(struct_path: Path):
    try:
        res = rd.analyse_structure(str(struct_path), lengths=(3,), verbose=False)
        if 3 in res:
            return int(res[3]["count"]), float(res[3]["Delta"])
    except Exception:
        pass
    return 0, np.nan


def get_3mr_altitude(struct_path: Path) -> float:
    """Mean Si-triangle geometric altitude h = 2*Area / side across all 3MRs."""
    try:
        atoms = ase.io.read(str(struct_path))
        pos_si, pos_o, cell_arr, _ = rd.load_structure(str(struct_path))
        adj, _ = rd.build_graph(pos_si, pos_o, cell_arr, atoms_obj=atoms)
        dist_mat = rd.bfs_distances(adj, len(pos_si))
        rings_3 = rd.find_rings_of_length(adj, 3, dist_mat)
        cell_mat = atoms.cell.array
        heights = []
        for r in rings_3:
            coords = [pos_si[r[i]] for i in range(3)]
            c0 = coords[0]
            c1 = c0 + find_mic(coords[1] - c0, cell_mat)[0]
            c2 = c0 + find_mic(coords[2] - c0, cell_mat)[0]
            s01 = np.linalg.norm(c1 - c0)
            s12 = np.linalg.norm(c2 - c1)
            s20 = np.linalg.norm(c0 - c2)
            area = 0.5 * np.linalg.norm(np.cross(c1 - c0, c2 - c0))
            heights.extend([2.0 * area / s12, 2.0 * area / s20, 2.0 * area / s01])
        return float(np.mean(heights)) if heights else np.nan
    except Exception:
        return np.nan


def parse_outcar_energy(outcar_path: Path) -> float:
    energy = np.nan
    with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "free  energy   TOTEN" in line:
                energy = float(line.split()[4])
    return energy


def main():
    out_dir = DATA_DIR / "T10_JU87"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. DFT Reference
    dft_rows = []
    dft_dir = RAW_DIR / "dft" / "JU87"
    for p_label, p_gpa in PRESSURES:
        simu_dir = dft_dir / p_label / "SIMU_final"
        contcar = simu_dir / "CONTCAR"
        outcar = simu_dir / "OUTCAR"
        if not contcar.exists() or not outcar.exists():
            continue
        at = ase.io.read(str(contcar))
        n_at = len(at)
        n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
        e_tot = parse_outcar_energy(outcar)
        vol = float(at.get_volume())
        a, b, c, alpha, beta, gamma = [float(x) for x in at.get_cell().cellpar()]
        sg_str, sg_num = get_sg(at)
        n3, d3 = get_3mr_stats(contcar)
        alt3 = get_3mr_altitude(contcar)
        dft_rows.append(
            {
                "Model": "DFT",
                "Structure": "JU-87_supercell_112",
                "Pressure_Label": p_label,
                "Pressure_GPa": p_gpa,
                "Num_Atoms": n_at,
                "Total_Energy_eV": e_tot,
                "Energy_per_atom_eV": e_tot / n_at,
                "Volume_ang3": vol,
                "Volume_per_atom_ang3": vol / n_at,
                "FD_Si_T_per_1000ang3": (n_si / vol) * 1000.0,
                "a_ang": a,
                "b_ang": b,
                "c_ang": c,
                "alpha_deg": alpha,
                "beta_deg": beta,
                "gamma_deg": gamma,
                "Space_Group": sg_str,
                "Space_Group_Number": sg_num,
                "Rings_3MR_count": n3,
                "Delta_3MR_ang": d3,
                "Altitude_3MR_ang": alt3,
            }
        )
    df_dft = pd.DataFrame(dft_rows)
    df_dft.to_csv(out_dir / "dft_reference_summary.tsv", sep="\t", index=False)
    print(f"Wrote dft_reference_summary.tsv ({len(df_dft)} rows)")

    dft_by_p = df_dft.set_index("Pressure_Label")
    e_dft_0 = float(dft_by_p.loc["posit_00.00GPa", "Energy_per_atom_eV"])

    # 2. Models vs DFT + NLC cell parameters
    comp_rows = []
    nlc_rows = []

    a_dft_neg04 = float(dft_by_p.loc["negat_00.40GPa", "a_ang"])
    b_dft_neg04 = float(dft_by_p.loc["negat_00.40GPa", "b_ang"])
    c_dft_neg04 = float(dft_by_p.loc["negat_00.40GPa", "c_ang"])
    v_dft_neg04 = float(dft_by_p.loc["negat_00.40GPa", "Volume_ang3"])
    c_dft_00 = float(dft_by_p.loc["posit_00.00GPa", "c_ang"])
    for _, r in df_dft.iterrows():
        nlc_rows.append(
            {
                "Model": "DFT",
                "Pressure_Label": r["Pressure_Label"],
                "Pressure_GPa": r["Pressure_GPa"],
                "a_ang": r["a_ang"],
                "b_ang": r["b_ang"],
                "c_ang": r["c_ang"],
                "alpha_deg": r["alpha_deg"],
                "beta_deg": r["beta_deg"],
                "gamma_deg": r["gamma_deg"],
                "Volume_ang3": r["Volume_ang3"],
                "Space_Group": r["Space_Group"],
                "a_a0_ratio_neg04": r["a_ang"] / a_dft_neg04,
                "b_b0_ratio_neg04": r["b_ang"] / b_dft_neg04,
                "c_c0_ratio_neg04": r["c_ang"] / c_dft_neg04,
                "V_V0_ratio_neg04": r["Volume_ang3"] / v_dft_neg04,
                "Delta_c_percent_neg04": (r["c_ang"] - c_dft_neg04) / c_dft_neg04 * 100.0,
                "c_c0_ratio_00": r["c_ang"] / c_dft_00,
                "Delta_c_percent_00": (r["c_ang"] - c_dft_00) / c_dft_00 * 100.0,
            }
        )

    for model in MODELS:
        opt_dir = RAW_DIR / "mlff_runs" / model / "Test_10_JU_Pressure" / "outputs_optimization"
        sum_tsv = opt_dir / f"summary_{model}.tsv"
        df_m = pd.read_csv(sum_tsv, sep="\t")
        m_by_p = df_m.set_index("Pressure_Label")
        e_m_0 = float(m_by_p.loc["posit_00.00GPa", "Energy_per_atom_eV"])
        a_m_neg04 = float(m_by_p.loc["negat_00.40GPa", "a_ang"])
        b_m_neg04 = float(m_by_p.loc["negat_00.40GPa", "b_ang"])
        c_m_neg04 = float(m_by_p.loc["negat_00.40GPa", "c_ang"])
        v_m_neg04 = float(m_by_p.loc["negat_00.40GPa", "Volume_ang3"])
        c_m_00 = float(m_by_p.loc["posit_00.00GPa", "c_ang"])

        for p_label, p_gpa in PRESSURES:
            if p_label not in m_by_p.index or p_label not in dft_by_p.index:
                continue
            rm = m_by_p.loc[p_label]
            rd_row = dft_by_p.loc[p_label]
            cif_path = opt_dir / p_label / "optimized.cif"
            n3_m, d3_m = get_3mr_stats(cif_path)
            alt3_m = get_3mr_altitude(cif_path)
            alt3_dft = float(rd_row["Altitude_3MR_ang"])
            de_strain_dft = (float(rd_row["Energy_per_atom_eV"]) - e_dft_0) * 1000.0
            de_strain_ml = (float(rm["Energy_per_atom_eV"]) - e_m_0) * 1000.0
            de_raw_mev = abs(float(rm["Energy_per_atom_eV"]) - float(rd_row["Energy_per_atom_eV"])) * 1000.0

            comp_rows.append(
                {
                    "Model": model,
                    "Pressure_Label": p_label,
                    "Pressure_GPa": p_gpa,
                    "Volume_DFT_ang3": float(rd_row["Volume_ang3"]),
                    "Volume_ML_ang3": float(rm["Volume_ang3"]),
                    "Delta_V_percent": (float(rm["Volume_ang3"]) - float(rd_row["Volume_ang3"])) / float(rd_row["Volume_ang3"]) * 100.0,
                    "Volume_per_atom_DFT_ang3": float(rd_row["Volume_per_atom_ang3"]),
                    "Volume_per_atom_ML_ang3": float(rm["Volume_per_atom_ang3"]),
                    "FD_Si_DFT": float(rd_row["FD_Si_T_per_1000ang3"]),
                    "FD_Si_ML": float(rm["FD_Si_T_per_1000ang3"]),
                    "Delta_FD_Si": float(rm["FD_Si_T_per_1000ang3"]) - float(rd_row["FD_Si_T_per_1000ang3"]),
                    "Energy_per_atom_DFT_eV": float(rd_row["Energy_per_atom_eV"]),
                    "Energy_per_atom_ML_eV": float(rm["Energy_per_atom_eV"]),
                    "Delta_E_strain_DFT_meV": de_strain_dft,
                    "Delta_E_strain_ML_meV": de_strain_ml,
                    "Delta_E_strain_err_meV": de_strain_ml - de_strain_dft,
                    "abs_Delta_E_strain_meV": abs(de_strain_ml - de_strain_dft),
                    "abs_Delta_E_raw_meV": de_raw_mev,
                    "abs_Delta_E_meV_per_atom": abs(de_strain_ml - de_strain_dft),
                    "Rings_3MR_DFT": int(rd_row["Rings_3MR_count"]),
                    "Rings_3MR_ML": n3_m,
                    "Delta_3MR_DFT_ang": float(rd_row["Delta_3MR_ang"]),
                    "Delta_3MR_ML_ang": d3_m,
                    "Delta_Delta_3MR_ang": d3_m - float(rd_row["Delta_3MR_ang"]),
                    "Altitude_3MR_DFT_ang": alt3_dft,
                    "Altitude_3MR_ML_ang": alt3_m,
                    "Delta_Altitude_3MR_ang": alt3_m - alt3_dft,
                    "Space_Group_DFT": rd_row["Space_Group"],
                    "Space_Group_ML": rm["Space_Group"],
                    "Status": rm["Status"],
                }
            )
            nlc_rows.append(
                {
                    "Model": model,
                    "Pressure_Label": p_label,
                    "Pressure_GPa": p_gpa,
                    "a_ang": float(rm["a_ang"]),
                    "b_ang": float(rm["b_ang"]),
                    "c_ang": float(rm["c_ang"]),
                    "alpha_deg": float(rm["alpha_deg"]),
                    "beta_deg": float(rm["beta_deg"]),
                    "gamma_deg": float(rm["gamma_deg"]),
                    "Volume_ang3": float(rm["Volume_ang3"]),
                    "Space_Group": rm["Space_Group"],
                    "a_a0_ratio_neg04": float(rm["a_ang"]) / a_m_neg04,
                    "b_b0_ratio_neg04": float(rm["b_ang"]) / b_m_neg04,
                    "c_c0_ratio_neg04": float(rm["c_ang"]) / c_m_neg04,
                    "V_V0_ratio_neg04": float(rm["Volume_ang3"]) / v_m_neg04,
                    "Delta_c_percent_neg04": (float(rm["c_ang"]) - c_m_neg04) / c_m_neg04 * 100.0,
                    "c_c0_ratio_00": float(rm["c_ang"]) / c_m_00,
                    "Delta_c_percent_00": (float(rm["c_ang"]) - c_m_00) / c_m_00 * 100.0,
                }
            )

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "ju87_models_vs_dft_comparison.tsv", sep="\t", index=False)
    df_comp.to_csv(out_dir / "ju87_models_vs_dft_comparison.csv", index=False)
    pd.DataFrame(nlc_rows).to_csv(out_dir / "ju87_cell_parameters_nlc_comparison.csv", index=False)
    print(f"Wrote ju87_models_vs_dft_comparison.{{tsv,csv}} ({len(df_comp)} rows) & ju87_cell_parameters_nlc_comparison.csv ({len(nlc_rows)} rows)")


if __name__ == "__main__":
    main()
