#!/usr/bin/env python3
"""
Process Test 11 All-Silica Framework Density vs Energy (0 GPa and multi-pressure).

Reads:
  - raw/dft/by_pressure/posit_00.00GPa/{coe,cri,tri,ZEO-5}/{CONTCAR,OUTCAR}
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_11_ZEO5_Minimization/outputs_optimization/summary_*.tsv
  - data/T00_compendium_728/{dft,MACE-SiO2,DeepMD,MACE-m0}_compendium_summary.tsv

Writes (to data/T11_all_silica_FD/):
  - dense_and_zeo5_dft_summary.tsv
  - zeo5_summary_{MACE-SiO2,DeepMD,MACE-m0}.tsv
  - T11_all_silica_energy_vs_density_summary.tsv
  - T11_all_silica_energy_vs_density_by_pressure_summary.tsv
"""

import shutil
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

EV_TO_KJMOL = 96.48533212
MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]
EXCLUDED_LEGACY = ["ANA", "ATS", "CFI", "ESV", "LOS"]
PRESSURES_MULTI = [
    ("negat_00.40GPa", -0.4),
    ("negat_00.20GPa", -0.2),
    ("posit_01.00GPa", 1.0),
    ("posit_01.50GPa", 1.5),
]


def parse_outcar_energy(outcar_path: Path) -> float:
    energy = np.nan
    with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "free  energy   TOTEN" in line:
                energy = float(line.split()[4])
    return energy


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


def extract_dense_and_zeo5_dft(out_dir: Path) -> pd.DataFrame:
    raw_summary = RAW_DIR / "dft" / "by_pressure" / "dense_and_zeo5_dft_summary.tsv"
    if raw_summary.exists():
        df = pd.read_csv(raw_summary, sep="\t")
        df["Path"] = df["Topology"].map(lambda t: f"raw/dft/by_pressure/posit_00.00GPa/{t}")
        df.to_csv(out_dir / "dense_and_zeo5_dft_summary.tsv", sep="\t", index=False)
        print(f"Wrote dense_and_zeo5_dft_summary.tsv ({len(df)} rows)")
        return df
    rows = []
    for topo in ["coe", "cri", "tri", "ZEO-5"]:
        tdir = RAW_DIR / "dft" / "by_pressure" / "posit_00.00GPa" / topo
        contcar = tdir / "CONTCAR"
        outcar = tdir / "OUTCAR"
        if not contcar.exists() or not outcar.exists():
            continue
        at = ase.io.read(str(contcar))
        n_at = len(at)
        e_tot = parse_outcar_energy(outcar)
        vol = float(at.get_volume())
        a, b, c, alpha, beta, gamma = [float(x) for x in at.get_cell().cellpar()]
        sg_str, sg_num = get_sg(at)
        rows.append(
            {
                "Topology": topo,
                "Pressure_Label": "posit_00.00GPa",
                "Pressure_GPa": 0.0,
                "Num_Atoms": n_at,
                "Total_Energy_eV": e_tot,
                "Energy_per_atom_eV": e_tot / n_at,
                "Volume_ang3": vol,
                "Volume_per_atom_ang3": vol / n_at,
                "a_ang": a,
                "b_ang": b,
                "c_ang": c,
                "alpha_deg": alpha,
                "beta_deg": beta,
                "gamma_deg": gamma,
                "Space_Group_1e-2": sg_str,
                "Space_Group_Number": sg_num,
                "Path": f"raw/dft/by_pressure/posit_00.00GPa/{topo}",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "dense_and_zeo5_dft_summary.tsv", sep="\t", index=False)
    print(f"Wrote dense_and_zeo5_dft_summary.tsv ({len(df)} rows)")
    return df


def main():
    out_dir = DATA_DIR / "T11_all_silica_FD"
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = DATA_DIR / "T00_compendium_728"

    df_extra_dft = extract_dense_and_zeo5_dft(out_dir)
    df_dft_comp = pd.read_csv(comp_dir / "dft_compendium_summary.tsv", sep="\t")
    df_dft_0 = pd.concat(
        [df_dft_comp[df_dft_comp["Pressure_Label"] == "posit_00.00GPa"], df_extra_dft],
        ignore_index=True,
    )
    df_dft_0 = df_dft_0[~df_dft_0["Topology"].isin(EXCLUDED_LEGACY)].drop_duplicates(subset=["Topology"]).copy()
    df_dft_0["DFT_FD"] = (df_dft_0["Num_Atoms"] / 3.0) * 1000.0 / df_dft_0["Volume_ang3"]
    df_dft_0["DFT_E_Si_kJ_mol"] = df_dft_0["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL

    e_dft_qua = float(df_dft_0.loc[df_dft_0["Topology"] == "qua", "DFT_E_Si_kJ_mol"].iloc[0])
    e_dft_sod = float(df_dft_0.loc[df_dft_0["Topology"] == "SOD", "DFT_E_Si_kJ_mol"].iloc[0])
    df_dft_0["DFT_dE_quartz_kJ_mol"] = df_dft_0["DFT_E_Si_kJ_mol"] - e_dft_qua
    df_dft_0["DFT_dE_sod_kJ_mol"] = df_dft_0["DFT_E_Si_kJ_mol"] - e_dft_sod

    master = df_dft_0[["Topology", "Num_Atoms", "DFT_FD", "DFT_E_Si_kJ_mol", "DFT_dE_quartz_kJ_mol", "DFT_dE_sod_kJ_mol"]].copy()

    model_comp_dfs = {}
    for model in MODELS:
        z_src = RAW_DIR / "mlff_runs" / model / "Test_11_ZEO5_Minimization" / "outputs_optimization" / f"summary_{model}.tsv"
        z_dst = out_dir / f"zeo5_summary_{model}.tsv"
        shutil.copy2(z_src, z_dst)
        df_z = pd.read_csv(z_dst, sep="\t").rename(columns={"Structure": "Topology"})
        df_m_comp = pd.read_csv(comp_dir / f"{model}_compendium_summary.tsv", sep="\t")
        model_comp_dfs[model] = df_m_comp
        df_m_0 = pd.concat([df_m_comp[df_m_comp["Pressure_Label"] == "posit_00.00GPa"], df_z], ignore_index=True)
        df_m_0 = df_m_0[~df_m_0["Topology"].isin(EXCLUDED_LEGACY)].drop_duplicates(subset=["Topology"]).copy()
        df_m_0[f"{model}_FD"] = (df_m_0["Num_Atoms"] / 3.0) * 1000.0 / df_m_0["Volume_ang3"]
        df_m_0[f"{model}_E_Si_kJ_mol"] = df_m_0["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL
        e_qua = float(df_m_0.loc[df_m_0["Topology"] == "qua", f"{model}_E_Si_kJ_mol"].iloc[0])
        e_sod = float(df_m_0.loc[df_m_0["Topology"] == "SOD", f"{model}_E_Si_kJ_mol"].iloc[0])
        df_m_0[f"{model}_dE_quartz_kJ_mol"] = df_m_0[f"{model}_E_Si_kJ_mol"] - e_qua
        df_m_0[f"{model}_dE_sod_kJ_mol"] = df_m_0[f"{model}_E_Si_kJ_mol"] - e_sod
        master = pd.merge(
            master,
            df_m_0[["Topology", f"{model}_FD", f"{model}_E_Si_kJ_mol", f"{model}_dE_quartz_kJ_mol", f"{model}_dE_sod_kJ_mol"]],
            on="Topology",
            how="left",
        )

    for model in MODELS:
        shift = float((master[f"{model}_E_Si_kJ_mol"] - master["DFT_E_Si_kJ_mol"]).mean())
        master[f"{model}_E_T_aligned_kJ_mol"] = master[f"{model}_E_Si_kJ_mol"] - shift
        master[f"{model}_E_diff_kJ_mol"] = master[f"{model}_E_Si_kJ_mol"] - master["DFT_E_Si_kJ_mol"]
        master[f"{model}_abs_E_diff_kJ_mol"] = master[f"{model}_E_diff_kJ_mol"].abs()
        master[f"{model}_dE_diff_quartz_kJ_mol"] = master[f"{model}_dE_quartz_kJ_mol"] - master["DFT_dE_quartz_kJ_mol"]
        master[f"{model}_abs_dE_diff_quartz_kJ_mol"] = master[f"{model}_dE_diff_quartz_kJ_mol"].abs()
        master[f"{model}_dE_diff_sod_kJ_mol"] = master[f"{model}_dE_sod_kJ_mol"] - master["DFT_dE_sod_kJ_mol"]
        master[f"{model}_abs_dE_diff_sod_kJ_mol"] = master[f"{model}_dE_diff_sod_kJ_mol"].abs()
        master[f"{model}_FD_diff"] = master[f"{model}_FD"] - master["DFT_FD"]

    master = master.sort_values("DFT_FD").reset_index(drop=True)
    master.to_csv(out_dir / "T11_all_silica_energy_vs_density_summary.tsv", sep="\t", index=False)
    print(f"Wrote T11_all_silica_energy_vs_density_summary.tsv ({len(master)} rows)")

    # Multi-pressure table
    df_perf = pd.read_csv(comp_dir / "T10_3model_compendium_performance_comparison.tsv", sep="\t")
    offset_map = dict(zip(df_perf["Model"], df_perf["Offset_Shift_eV_atom"]))

    mp_chunks = []
    for p_label, p_gpa in PRESSURES_MULTI:
        sub_d = df_dft_comp[
            (df_dft_comp["Pressure_Label"] == p_label) & (~df_dft_comp["Topology"].isin(EXCLUDED_LEGACY))
        ].copy()
        sub_d["DFT_FD"] = (sub_d["Num_Atoms"] / 3.0) * 1000.0 / sub_d["Volume_ang3"]
        sub_d["DFT_E_Si_kJ_mol"] = sub_d["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL
        sub_d = sub_d.rename(columns={"Energy_per_atom_eV": "DFT_Energy_per_atom_eV"})
        merged = sub_d[["Topology", "Num_Atoms", "Pressure_Label", "DFT_FD", "DFT_E_Si_kJ_mol", "DFT_Energy_per_atom_eV"]].copy()
        for model in MODELS:
            sub_m = model_comp_dfs[model][model_comp_dfs[model]["Pressure_Label"] == p_label].copy()
            sub_m[f"{model}_FD"] = (sub_m["Num_Atoms"] / 3.0) * 1000.0 / sub_m["Volume_ang3"]
            sub_m[f"{model}_E_Si_kJ_mol"] = sub_m["Energy_per_atom_eV"] * 3.0 * EV_TO_KJMOL
            sub_m[f"{model}_Energy_aligned_eV"] = sub_m["Energy_per_atom_eV"] - offset_map[model]
            merged = pd.merge(
                merged,
                sub_m[["Topology", f"{model}_FD", f"{model}_E_Si_kJ_mol", f"{model}_Energy_aligned_eV"]],
                on="Topology",
                how="inner",
            )
            merged[f"{model}_abs_err_meV_at"] = (merged[f"{model}_Energy_aligned_eV"] - merged["DFT_Energy_per_atom_eV"]).abs() * 1000.0
            merged[f"{model}_abs_err_kJ_mol"] = merged[f"{model}_abs_err_meV_at"] * 3.0 * EV_TO_KJMOL / 1000.0
        merged["Pressure_GPa"] = p_gpa
        mp_chunks.append(merged)

    df_mp = pd.concat(mp_chunks, ignore_index=True)
    df_mp.to_csv(out_dir / "T11_all_silica_energy_vs_density_by_pressure_summary.tsv", sep="\t", index=False)
    print(f"Wrote T11_all_silica_energy_vs_density_by_pressure_summary.tsv ({len(df_mp)} rows)")


if __name__ == "__main__":
    main()
