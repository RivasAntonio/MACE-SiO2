#!/usr/bin/env python3
"""
Process the 728-structure DFT vs MLFF compendium benchmark from Drive-MACE-SiO2/raw/.

Reads:
  - raw/dft/by_pressure/<pressure>/<topo>/{CONTCAR,OUTCAR}
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/compendium_by_pressure/<pressure>/<topo>/{optimized.xyz,opt_rfo.log}
  - data/T00_compendium_728/iza_zeolite_pore_descriptors.tsv (curated IZA reference)

Writes (to data/T00_compendium_728/):
  - dft_compendium_summary.tsv
  - MACE-SiO2_compendium_summary.tsv
  - DeepMD_compendium_summary.tsv
  - MACE-m0_compendium_summary.tsv
  - benchmark_728_quartz_referenced.csv
  - T10_3model_compendium_performance_comparison.tsv
  - T10_3model_by_pressure_comparison.tsv
  - T10_3model_geometry_and_rings_summary.tsv
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from ase.neighborlist import NeighborList
from scipy.stats import pearsonr, spearmanr

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

_PROC_DIR = Path(__file__).resolve().parent
if str(_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(_PROC_DIR))

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

try:
    import ring_distorsion
    HAS_RING_TOOL = True
except ImportError:
    HAS_RING_TOOL = False

MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]
PRESSURE_ORDER = [
    "negat_00.40GPa",
    "negat_00.20GPa",
    "posit_00.00GPa",
    "posit_01.00GPa",
    "posit_01.50GPa",
]
PRESSURE_MAP_GPA = {
    "negat_00.40GPa": -0.4,
    "negat_00.20GPa": -0.2,
    "posit_00.00GPa": 0.0,
    "posit_01.00GPa": 1.0,
    "posit_01.50GPa": 1.5,
}
NON_ZEOLITE_TOPOS = {"coe", "cri", "tri", "ZEO-5"}
EXCLUDED_LEGACY_TOPOLOGIES = ["ANA", "ATS", "CFI", "ESV", "LOS"]
GPA_A3_TO_EV = 1.0 / 160.2176634
EV_TO_KJMOL = 96.48533212
ATOMS_PER_SIO2 = 3.0


def parse_pressure_val(p_str: str) -> float:
    if p_str in PRESSURE_MAP_GPA:
        return PRESSURE_MAP_GPA[p_str]
    if "negat" in p_str:
        return -float(p_str.replace("negat_", "").replace("GPa", ""))
    if "posit" in p_str:
        return float(p_str.replace("posit_", "").replace("GPa", ""))
    try:
        return float(p_str.replace("GPa", ""))
    except ValueError:
        return np.nan


def parse_outcar_energy(outcar_path: Path) -> float:
    energy = np.nan
    try:
        with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "free  energy   TOTEN" in line:
                    energy = float(line.split()[4])
    except Exception:
        pass
    return energy


def get_space_group_1e2(atoms, symprec: float = 1e-2):
    if not HAS_SPGLIB:
        return "Unknown", 0
    try:
        cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if dataset is None:
            return "Unknown", 0
        num = getattr(dataset, "number", dataset.get("number") if isinstance(dataset, dict) else 0)
        intl = getattr(dataset, "international", dataset.get("international") if isinstance(dataset, dict) else "Unknown")
        return intl, int(num)
    except Exception as exc:
        return f"Error ({exc})", 0


def _extract_dft_worker(task):
    p_label, topo, topo_dir_str = task
    topo_dir = Path(topo_dir_str)
    p_val = parse_pressure_val(p_label)
    outcar = topo_dir / "OUTCAR"
    contcar = topo_dir / "CONTCAR"
    energy_tot = parse_outcar_energy(outcar) if outcar.exists() else np.nan
    n_atoms = 0
    vol = vol_per_atom = np.nan
    a = b = c = alpha = beta = gamma = np.nan
    energy_per_atom = np.nan
    sg_symbol, sg_num = "N/A", 0
    if contcar.exists() and contcar.stat().st_size > 0:
        atoms = ase.io.read(str(contcar))
        n_atoms = len(atoms)
        vol = float(atoms.get_volume())
        vol_per_atom = vol / n_atoms
        a, b, c, alpha, beta, gamma = [float(x) for x in atoms.get_cell().cellpar()]
        if not np.isnan(energy_tot) and n_atoms > 0:
            energy_per_atom = energy_tot / n_atoms
        sg_symbol, sg_num = get_space_group_1e2(atoms, symprec=1e-2)
    return {
        "Topology": topo,
        "Pressure_Label": p_label,
        "Pressure_GPa": p_val,
        "Num_Atoms": n_atoms,
        "Total_Energy_eV": energy_tot,
        "Energy_per_atom_eV": energy_per_atom,
        "Volume_ang3": vol,
        "Volume_per_atom_ang3": vol_per_atom,
        "a_ang": a,
        "b_ang": b,
        "c_ang": c,
        "alpha_deg": alpha,
        "beta_deg": beta,
        "gamma_deg": gamma,
        "Space_Group_1e-2": f"{sg_symbol} ({sg_num})" if sg_num > 0 else sg_symbol,
        "Space_Group_Number": sg_num,
        "Path": f"raw/dft/by_pressure/{p_label}/{topo}",
    }


def _extract_mlff_worker(task):
    model_name, p_label, topo, topo_dir_str = task
    topo_dir = Path(topo_dir_str)
    opt_xyz = topo_dir / "optimized.xyz"
    opt_rfo = topo_dir / "opt_rfo.log"
    p_val = parse_pressure_val(p_label)
    atoms = ase.io.read(str(opt_xyz))
    n_at = len(atoms)
    e_tot = float(atoms.get_potential_energy())
    vol = float(atoms.get_volume())
    a, b, c, alpha, beta, gamma = [float(x) for x in atoms.get_cell().cellpar()]
    sg_symbol, sg_num = get_space_group_1e2(atoms, symprec=1e-2)
    status = "Converged"
    if opt_rfo.exists():
        try:
            last = opt_rfo.read_text().strip().splitlines()[-1]
            if float(last.split()[-1]) > 1e-3:
                status = "Not_Converged"
        except Exception:
            pass
    return {
        "Model": model_name,
        "Topology": topo,
        "Pressure_Label": p_label,
        "Pressure_GPa": p_val,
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
        "Space_Group_1e-2": f"{sg_symbol} ({sg_num})" if sg_num > 0 else sg_symbol,
        "Space_Group_Number": sg_num,
        "Status": status,
    }


def extract_compendium_summaries(out_dir: Path, n_workers: int):
    dft_base = RAW_DIR / "dft" / "by_pressure"
    dft_tasks = []
    for p_label in sorted(d.name for d in dft_base.iterdir() if d.is_dir()):
        p_dir = dft_base / p_label
        for topo_dir in sorted(d for d in p_dir.iterdir() if d.is_dir()):
            if topo_dir.name in NON_ZEOLITE_TOPOS:
                continue
            dft_tasks.append((p_label, topo_dir.name, str(topo_dir)))

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        dft_records = list(pool.map(_extract_dft_worker, dft_tasks))
    df_dft = pd.DataFrame(dft_records)
    # Exclude legacy/PBE outliers (e.g. ESV and PBE posit_00.00GPa/STT)
    df_dft = df_dft[df_dft["Energy_per_atom_eV"] < -9.0].reset_index(drop=True)
    df_dft.to_csv(out_dir / "dft_compendium_summary.tsv", sep="\t", index=False)
    print(f"Wrote dft_compendium_summary.tsv ({len(df_dft)} rows)")

    model_dfs = {}
    for model_name in MODELS:
        m_base = RAW_DIR / "mlff_runs" / model_name / "compendium_by_pressure"
        m_tasks = []
        for p_label in sorted(d.name for d in m_base.iterdir() if d.is_dir()):
            p_dir = m_base / p_label
            for topo_dir in sorted(d for d in p_dir.iterdir() if d.is_dir()):
                if (topo_dir / "optimized.xyz").exists():
                    m_tasks.append((model_name, p_label, topo_dir.name, str(topo_dir)))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            m_records = list(pool.map(_extract_mlff_worker, m_tasks))
        df_m = pd.DataFrame(m_records)
        df_m.to_csv(out_dir / f"{model_name}_compendium_summary.tsv", sep="\t", index=False)
        model_dfs[model_name] = df_m
        print(f"Wrote {model_name}_compendium_summary.tsv ({len(df_m)} rows)")

    return df_dft, model_dfs


def build_quartz_referenced_csv(df_dft: pd.DataFrame, model_dfs: dict, out_dir: Path):
    tables = {"DFT": df_dft[~df_dft["Topology"].isin(EXCLUDED_LEGACY_TOPOLOGIES)].copy()}
    for m in MODELS:
        tables[m] = model_dfs[m].copy()

    qua_refs = {}
    for name, df in tables.items():
        sub = df[(df["Topology"] == "qua") & (df["Pressure_Label"] == "posit_00.00GPa")]
        assert len(sub) == 1, f"Expected 1 qua@0GPa row for {name}, got {len(sub)}"
        qua_refs[name] = float(sub["Energy_per_atom_eV"].iloc[0])

    merged = tables["DFT"][
        [
            "Topology",
            "Pressure_Label",
            "Pressure_GPa",
            "Num_Atoms",
            "Volume_ang3",
            "Volume_per_atom_ang3",
            "Energy_per_atom_eV",
        ]
    ].rename(
        columns={
            "Volume_ang3": "Volume_ang3_DFT",
            "Volume_per_atom_ang3": "Volume_per_atom_ang3_DFT",
            "Energy_per_atom_eV": "E_per_atom_eV_DFT",
        }
    )

    for name in MODELS:
        sub = tables[name][
            [
                "Topology",
                "Pressure_Label",
                "Volume_ang3",
                "Volume_per_atom_ang3",
                "Energy_per_atom_eV",
            ]
        ].rename(
            columns={
                "Volume_ang3": f"Volume_ang3_{name}",
                "Volume_per_atom_ang3": f"Volume_per_atom_ang3_{name}",
                "Energy_per_atom_eV": f"E_per_atom_eV_{name}",
            }
        )
        merged = pd.merge(merged, sub, on=["Pressure_Label", "Topology"], how="inner")

    merged["Num_Si"] = merged["Num_Atoms"] / ATOMS_PER_SIO2
    for name in ["DFT"] + MODELS:
        e_ref = qua_refs[name]
        e_col = f"E_per_atom_eV_{name}"
        v_atom_col = f"Volume_per_atom_ang3_{name}"
        v_col = f"Volume_ang3_{name}"
        h_col = f"H_per_atom_eV_{name}"
        merged[h_col] = merged[e_col] + merged["Pressure_GPa"] * merged[v_atom_col] * GPA_A3_TO_EV
        merged[f"FD_T_per_1000A3_{name}"] = (merged["Num_Si"] / merged[v_col]) * 1000.0
        merged[f"dE_eV_atom_{name}"] = merged[e_col] - e_ref
        merged[f"dH_eV_atom_{name}"] = merged[h_col] - e_ref
        merged[f"dE_kJ_molSi_{name}"] = merged[f"dE_eV_atom_{name}"] * ATOMS_PER_SIO2 * EV_TO_KJMOL
        merged[f"dH_kJ_molSi_{name}"] = merged[f"dH_eV_atom_{name}"] * ATOMS_PER_SIO2 * EV_TO_KJMOL

    for name in MODELS:
        merged[f"err_dE_meV_atom_{name}"] = (merged[f"dE_eV_atom_{name}"] - merged["dE_eV_atom_DFT"]) * 1000.0
        merged[f"err_dH_meV_atom_{name}"] = (merged[f"dH_eV_atom_{name}"] - merged["dH_eV_atom_DFT"]) * 1000.0
        merged[f"err_dE_kJ_molSi_{name}"] = merged[f"dE_kJ_molSi_{name}"] - merged["dE_kJ_molSi_DFT"]
        merged[f"err_dH_kJ_molSi_{name}"] = merged[f"dH_kJ_molSi_{name}"] - merged["dH_kJ_molSi_DFT"]

    merged = merged.sort_values(["Pressure_GPa", "Topology"]).reset_index(drop=True)
    ordered_cols = ["Topology", "Pressure_Label", "Pressure_GPa", "Num_Atoms", "Num_Si"]
    for name in ["DFT"] + MODELS:
        ordered_cols.extend(
            [
                f"Volume_ang3_{name}",
                f"FD_T_per_1000A3_{name}",
                f"E_per_atom_eV_{name}",
                f"H_per_atom_eV_{name}",
                f"dE_eV_atom_{name}",
                f"dH_eV_atom_{name}",
                f"dE_kJ_molSi_{name}",
                f"dH_kJ_molSi_{name}",
            ]
        )
    for name in MODELS:
        ordered_cols.extend(
            [
                f"err_dE_meV_atom_{name}",
                f"err_dH_meV_atom_{name}",
                f"err_dE_kJ_molSi_{name}",
                f"err_dH_kJ_molSi_{name}",
            ]
        )
    out_csv = out_dir / "benchmark_728_quartz_referenced.csv"
    merged[ordered_cols].to_csv(out_csv, index=False)
    print(f"Wrote benchmark_728_quartz_referenced.csv ({len(merged)} rows)")


def build_performance_tables(df_dft: pd.DataFrame, model_dfs: dict, out_dir: Path):
    dft_clean = df_dft[~df_dft["Topology"].isin(EXCLUDED_LEGACY_TOPOLOGIES)].copy()
    perf_summary = []
    pressure_summary = []
    offset_map = {}

    for m_name in ["MACE-SiO2", "MACE-m0", "DeepMD"]:
        df_m = model_dfs[m_name]
        merged = pd.merge(dft_clean, df_m, on=["Pressure_Label", "Topology"], suffixes=("_dft", "_mlff"))
        offset_eV = float((merged["Energy_per_atom_eV_mlff"] - merged["Energy_per_atom_eV_dft"]).mean())
        offset_map[m_name] = offset_eV
        merged["Energy_per_atom_eV_aligned"] = merged["Energy_per_atom_eV_mlff"] - offset_eV
        merged["dE_aligned_meV"] = (merged["Energy_per_atom_eV_aligned"] - merged["Energy_per_atom_eV_dft"]) * 1000.0
        merged["abs_dE_meV"] = merged["dE_aligned_meV"].abs()
        merged["dV_pct"] = ((merged["Volume_ang3_mlff"] - merged["Volume_ang3_dft"]) / merged["Volume_ang3_dft"]) * 100.0
        merged["abs_dV_pct"] = merged["dV_pct"].abs()
        merged["ED_dft"] = merged["Total_Energy_eV_dft"] / merged["Volume_ang3_dft"]
        merged["ED_mlff"] = (merged["Total_Energy_eV_mlff"] - offset_eV * merged["Num_Atoms_mlff"]) / merged["Volume_ang3_mlff"]
        merged["abs_dED"] = (merged["ED_mlff"] - merged["ED_dft"]).abs()

        r_val, _ = pearsonr(merged["Energy_per_atom_eV_dft"], merged["Energy_per_atom_eV_aligned"])
        rho_val, _ = spearmanr(merged["Energy_per_atom_eV_dft"], merged["Energy_per_atom_eV_aligned"])
        ss_tot = np.sum((merged["Energy_per_atom_eV_dft"] - merged["Energy_per_atom_eV_dft"].mean()) ** 2)
        ss_res = np.sum((merged["Energy_per_atom_eV_dft"] - merged["Energy_per_atom_eV_aligned"]) ** 2)
        r2 = 1.0 - (ss_res / ss_tot)

        perf_summary.append(
            {
                "Model": m_name,
                "N_structures": len(merged),
                "Offset_Shift_eV_atom": offset_eV,
                "Energy_MAE_meV": merged["abs_dE_meV"].mean(),
                "Energy_Median_meV": merged["abs_dE_meV"].median(),
                "Energy_RMSE_meV": np.sqrt(np.mean(merged["dE_aligned_meV"] ** 2)),
                "Energy_Max_meV": merged["abs_dE_meV"].max(),
                "Pearson_r": r_val,
                "Spearman_rho": rho_val,
                "R2": r2,
                "Volume_MAE_pct": merged["abs_dV_pct"].mean(),
                "Volume_Median_pct": merged["abs_dV_pct"].median(),
                "Volume_RMSE_pct": np.sqrt(np.mean(merged["dV_pct"] ** 2)),
                "Volume_Max_pct": merged["abs_dV_pct"].max(),
                "Energy_Density_MAE_eV_A3": merged["abs_dED"].mean(),
            }
        )

        for p_lab in PRESSURE_ORDER:
            sub = merged[merged["Pressure_Label"] == p_lab]
            if not sub.empty:
                ss_tot_p = np.sum((sub["Energy_per_atom_eV_dft"] - sub["Energy_per_atom_eV_dft"].mean()) ** 2)
                ss_res_p = np.sum((sub["Energy_per_atom_eV_dft"] - sub["Energy_per_atom_eV_aligned"]) ** 2)
                pressure_summary.append(
                    {
                        "Model": m_name,
                        "Pressure_Label": p_lab,
                        "Pressure_GPa": PRESSURE_MAP_GPA[p_lab],
                        "N_structures": len(sub),
                        "Energy_MAE_meV": sub["abs_dE_meV"].mean(),
                        "Energy_Median_meV": sub["abs_dE_meV"].median(),
                        "Energy_RMSE_meV": np.sqrt(np.mean(sub["dE_aligned_meV"] ** 2)),
                        "R2": 1.0 - (ss_res_p / ss_tot_p),
                        "Volume_MAE_pct": sub["abs_dV_pct"].mean(),
                        "Volume_Median_pct": sub["abs_dV_pct"].median(),
                        "Volume_RMSE_pct": np.sqrt(np.mean(sub["dV_pct"] ** 2)),
                    }
                )

    pd.DataFrame(perf_summary).to_csv(out_dir / "T10_3model_compendium_performance_comparison.tsv", sep="\t", index=False)
    pd.DataFrame(pressure_summary).to_csv(out_dir / "T10_3model_by_pressure_comparison.tsv", sep="\t", index=False)
    print(f"Wrote T10_3model_compendium_performance_comparison.tsv & T10_3model_by_pressure_comparison.tsv")
    return offset_map


def compute_geometry_fast(atoms, cutoff: float = 2.1):
    nl = NeighborList([cutoff / 2.0] * len(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    positions = atoms.get_positions()
    cell = atoms.get_cell()
    symbols = atoms.get_chemical_symbols()

    si_o_bonds = []
    o_si_o_angles = []
    si_o_si_angles = []

    for i, sym in enumerate(symbols):
        if sym == "Si":
            indices, offsets = nl.get_neighbors(i)
            o_neighbors = []
            for j, offset in zip(indices, offsets):
                if symbols[j] == "O":
                    pos_j = positions[j] + np.dot(offset, cell)
                    d = np.linalg.norm(positions[i] - pos_j)
                    if d < cutoff:
                        si_o_bonds.append(d)
                        o_neighbors.append(pos_j)
            n_o = len(o_neighbors)
            for a in range(n_o):
                for b in range(a + 1, n_o):
                    v1 = o_neighbors[a] - positions[i]
                    v2 = o_neighbors[b] - positions[i]
                    cos_ang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    o_si_o_angles.append(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
        elif sym == "O":
            indices, offsets = nl.get_neighbors(i)
            si_neighbors = []
            for j, offset in zip(indices, offsets):
                if symbols[j] == "Si":
                    pos_j = positions[j] + np.dot(offset, cell)
                    d = np.linalg.norm(positions[i] - pos_j)
                    if d < cutoff:
                        si_neighbors.append(pos_j)
            if len(si_neighbors) == 2:
                v1 = si_neighbors[0] - positions[i]
                v2 = si_neighbors[1] - positions[i]
                cos_ang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                si_o_si_angles.append(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))

    return (
        float(np.mean(si_o_bonds)) if si_o_bonds else np.nan,
        float(np.mean(o_si_o_angles)) if o_si_o_angles else np.nan,
        float(np.mean(si_o_si_angles)) if si_o_si_angles else np.nan,
    )


def get_biggest_essential_ring(atoms, topo: str, iza_ring_val):
    if pd.notna(iza_ring_val):
        return int(iza_ring_val)
    if HAS_RING_TOOL:
        try:
            pos = atoms.get_positions()
            cell = atoms.get_cell().array
            symbols = atoms.get_chemical_symbols()
            t_idx = [i for i, s in enumerate(symbols) if s == "Si"]
            o_idx = [i for i, s in enumerate(symbols) if s == "O"]
            adj, dist, _ = ring_distorsion.build_graph(pos[t_idx], pos[o_idx], cell, atoms_obj=atoms)
            rings_dict = ring_distorsion.discover_all_ring_lengths(adj, dist, min_L=3, max_L=16)
            active_rings = [L for L, rlist in rings_dict.items() if len(rlist) > 0]
            if active_rings:
                return int(max(active_rings))
        except Exception:
            pass
    return 10


def _geometry_worker(task):
    p_label, topo, e_dft_atom, iza_ring_val, raw_dft_dir_str, mlff_dirs_dict = task
    p_gpa = PRESSURE_MAP_GPA.get(p_label, 0.0)
    atoms_dft = ase.io.read(str(Path(raw_dft_dir_str) / p_label / topo / "CONTCAR"))
    d_sio_dft, o_si_o_dft, si_o_si_dft = compute_geometry_fast(atoms_dft)
    n_at = len(atoms_dft)
    v_dft = float(atoms_dft.get_volume())
    fd_dft = (n_at / 3.0) * 1000.0 / v_dft
    ring_size = get_biggest_essential_ring(atoms_dft, topo, iza_ring_val)

    rec = {
        "Pressure_Label": p_label,
        "Pressure_GPa": p_gpa,
        "Topology": topo,
        "Num_Atoms": n_at,
        "Biggest_Essential_Ring": ring_size,
        "Ring_Category": f"{ring_size}MR" if ring_size < 14 else "14MR+",
        "DFT_Energy_per_atom_eV": e_dft_atom,
        "DFT_Volume_ang3": v_dft,
        "DFT_FD": fd_dft,
        "DFT_d_SiO_ang": d_sio_dft,
        "DFT_O_Si_O_deg": o_si_o_dft,
        "DFT_Si_O_Si_deg": si_o_si_dft,
    }

    for m_name in ["MACE-SiO2", "MACE-m0", "DeepMD"]:
        m_dir = Path(mlff_dirs_dict[m_name]) / p_label / topo
        m_struct = m_dir / "optimized.cif"
        if not m_struct.exists():
            m_struct = m_dir / "optimized.xyz"
        if m_struct.exists():
            atoms_m = ase.io.read(str(m_struct))
            d_sio_m, o_si_o_m, si_o_si_m = compute_geometry_fast(atoms_m)
            v_m = float(atoms_m.get_volume())
            fd_m = (len(atoms_m) / 3.0) * 1000.0 / v_m
            rec[f"{m_name}_Volume_ang3"] = v_m
            rec[f"{m_name}_FD"] = fd_m
            rec[f"{m_name}_d_SiO_ang"] = d_sio_m
            rec[f"{m_name}_O_Si_O_deg"] = o_si_o_m
            rec[f"{m_name}_Si_O_Si_deg"] = si_o_si_m
        else:
            rec[f"{m_name}_Volume_ang3"] = np.nan
            rec[f"{m_name}_FD"] = np.nan
            rec[f"{m_name}_d_SiO_ang"] = np.nan
            rec[f"{m_name}_O_Si_O_deg"] = np.nan
            rec[f"{m_name}_Si_O_Si_deg"] = np.nan
    return rec


def build_geometry_and_rings_table(
    df_dft: pd.DataFrame, model_dfs: dict, offset_map: dict, out_dir: Path, n_workers: int
):
    iza_tsv = out_dir / "iza_zeolite_pore_descriptors.tsv"
    iza_ring_map = {}
    if iza_tsv.exists():
        df_iza = pd.read_csv(iza_tsv, sep="\t")
        iza_ring_map = dict(zip(df_iza["Topology"], df_iza["Max_Ring_Size"]))

    raw_dft_dir = RAW_DIR / "dft" / "by_pressure"
    mlff_dirs = {
        m: str(RAW_DIR / "mlff_runs" / m / "compendium_by_pressure")
        for m in ["MACE-SiO2", "MACE-m0", "DeepMD"]
    }

    valid_keys = None
    for m in ["MACE-SiO2", "MACE-m0", "DeepMD"]:
        keys = set(zip(model_dfs[m]["Pressure_Label"], model_dfs[m]["Topology"]))
        valid_keys = keys if valid_keys is None else (valid_keys & keys)

    dft_clean = df_dft[
        (~df_dft["Topology"].isin(EXCLUDED_LEGACY_TOPOLOGIES))
        & (df_dft.apply(lambda r: (r["Pressure_Label"], r["Topology"]) in valid_keys, axis=1))
    ].copy().reset_index(drop=True)

    tasks = [
        (
            r["Pressure_Label"],
            r["Topology"],
            float(r["Energy_per_atom_eV"]),
            iza_ring_map.get(r["Topology"], np.nan),
            str(raw_dft_dir),
            mlff_dirs,
        )
        for _, r in dft_clean.iterrows()
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        records = list(pool.map(_geometry_worker, tasks))
    df_res = pd.DataFrame(records)

    df_res_keys = df_res["Pressure_Label"] + "_" + df_res["Topology"]
    for m_name in ["MACE-SiO2", "MACE-m0", "DeepMD"]:
        df_m = model_dfs[m_name]
        merged_m = pd.merge(
            df_res[["Pressure_Label", "Topology", "DFT_Energy_per_atom_eV"]],
            df_m,
            on=["Pressure_Label", "Topology"],
        )
        offset = offset_map.get(m_name, 0.0)
        e_aligned = merged_m["Energy_per_atom_eV"] - offset
        abs_dE = ((e_aligned - merged_m["DFT_Energy_per_atom_eV"]) * 1000.0).abs()
        keys = merged_m["Pressure_Label"] + "_" + merged_m["Topology"]
        df_res[f"{m_name}_abs_dE_meV"] = df_res_keys.map(dict(zip(keys, abs_dE)))
        df_res[f"{m_name}_Energy_per_atom_eV"] = df_res_keys.map(dict(zip(keys, e_aligned)))

    out_tsv = out_dir / "T10_3model_geometry_and_rings_summary.tsv"
    df_res.to_csv(out_tsv, sep="\t", index=False)
    print(f"Wrote T10_3model_geometry_and_rings_summary.tsv ({len(df_res)} rows)")


def main():
    t0 = time.time()
    out_dir = DATA_DIR / "T00_compendium_728"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Processing T00 compendium from {RAW_DIR} (workers={n_workers})...")
    df_dft, model_dfs = extract_compendium_summaries(out_dir, n_workers)
    build_quartz_referenced_csv(df_dft, model_dfs, out_dir)
    offset_map = build_performance_tables(df_dft, model_dfs, out_dir)
    build_geometry_and_rings_table(df_dft, model_dfs, offset_map, out_dir, n_workers)
    print(f"T00 compendium processing completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
