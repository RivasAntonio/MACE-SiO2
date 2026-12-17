#!/usr/bin/env python3
"""
Process Test 13 PST-29 (PWN) 0-2 GPa compression, decompression, and min-energy sweeps.

Reads:
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_13_PWN/outputs_optimization/{compression,decompression,min_energy}/
  - raw/dft/PWN/RHO_G2_*GPa.cif

Writes (to data/T13_PST29_PWN/):
  - T13_PWN_{compression,decompression,min_energy}_models_vs_dft.tsv
"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

_PROC_DIR = Path(__file__).resolve().parent
if str(_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(_PROC_DIR))
from ring_distorsion import analyse_structure

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]
PRESSURES = [round(p, 1) for p in np.arange(0.0, 2.05, 0.1)]


def find_structure_file(directory: Path, p_val: float, ext: str = "cif"):
    p_str = f"{abs(p_val):.1f}GPa"
    for c in [directory / f"optimized_{p_str}.{ext}", directory / f"optimized_-{p_str}.{ext}"]:
        if c.exists():
            return c
    matches = [m for m in directory.glob(f"optimized_*{p_str}.{ext}") if "_fire_" not in m.name]
    return matches[0] if matches else None


def compute_ring_delta(file_path: str) -> float:
    try:
        res = analyse_structure(file_path, lengths=(8,), verbose=False)
        return float(res[8]["Delta"])
    except Exception:
        return np.nan


def get_sg(atoms) -> str:
    if not HAS_SPGLIB:
        return "Unknown"
    try:
        ds = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers()),
            symprec=1e-2,
        )
        return getattr(ds, "international", "Unknown") if ds else "Unknown"
    except Exception:
        return "Unknown"


def extract_branch(branch_name: str, n_workers: int) -> pd.DataFrame:
    records = []
    files_for_delta = []

    for model_name in MODELS:
        mdir = RAW_DIR / "mlff_runs" / model_name / "Test_13_PWN"
        opt_dir = mdir / "outputs_optimization" / branch_name
        summary_tsv = opt_dir / f"PWN_{branch_name}_summary.tsv"
        if branch_name == "min_energy" and not summary_tsv.exists():
            summary_tsv = mdir / "outputs_optimization" / "PWN_min_energy_summary.tsv"

        energy_map = {}
        if summary_tsv.exists():
            df_s = pd.read_csv(summary_tsv, sep="\t")
            for _, r in df_s.iterrows():
                energy_map[round(abs(float(r["Pressure_GPa"])), 1)] = {
                    "Total_Energy_eV": float(r.get("Total_Energy_eV", np.nan)),
                    "Energy_per_atom_eV": float(r.get("Energy_per_atom_eV", np.nan)),
                }

        for p in PRESSURES:
            fpath = find_structure_file(opt_dir, p, "cif") or find_structure_file(opt_dir, p, "xyz")
            if fpath is None:
                continue
            at = read(str(fpath))
            vol = float(at.get_volume())
            a, b, c, alpha, beta, gamma = [float(v) for v in at.cell.cellpar()]
            n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
            e_tot = energy_map.get(p, {}).get("Total_Energy_eV", np.nan)
            e_pa = energy_map.get(p, {}).get("Energy_per_atom_eV", np.nan)
            if np.isnan(e_tot):
                try:
                    e_tot = float(at.get_potential_energy())
                    e_pa = e_tot / len(at)
                except Exception:
                    pass
            records.append(
                {
                    "Model": model_name,
                    "Run_Label": f"{model_name} (Test 13 FIRE+RFO)",
                    "Branch": branch_name,
                    "Pressure_GPa": p,
                    "Volume_A3": vol,
                    "a_A": a,
                    "b_A": b,
                    "c_A": c,
                    "alpha_deg": alpha,
                    "beta_deg": beta,
                    "gamma_deg": gamma,
                    "FD_Si_1000A3": (n_si / vol) * 1000.0,
                    "Space_Group": get_sg(at),
                    "Total_Energy_eV": e_tot,
                    "Energy_per_atom_eV": e_pa,
                    "Delta_8MR_A": np.nan,
                }
            )
            files_for_delta.append((len(records) - 1, str(fpath)))

    for p_cif in sorted((RAW_DIR / "dft" / "PWN").glob("RHO_G2_*GPa.cif")):
        m = re.search(r"RHO_G2_([\d\.]+)GPa\.cif", p_cif.name)
        if not m:
            continue
        p = float(m.group(1))
        at = read(str(p_cif))
        vol = float(at.get_volume())
        a, b, c, alpha, beta, gamma = [float(v) for v in at.cell.cellpar()]
        n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
        records.append(
            {
                "Model": "DFT (r2SCAN+rVV10)",
                "Run_Label": "DFT Reference",
                "Branch": "reference",
                "Pressure_GPa": p,
                "Volume_A3": vol,
                "a_A": a,
                "b_A": b,
                "c_A": c,
                "alpha_deg": alpha,
                "beta_deg": beta,
                "gamma_deg": gamma,
                "FD_Si_1000A3": (n_si / vol) * 1000.0,
                "Space_Group": get_sg(at),
                "Total_Energy_eV": np.nan,
                "Energy_per_atom_eV": np.nan,
                "Delta_8MR_A": np.nan,
            }
        )
        files_for_delta.append((len(records) - 1, str(p_cif)))

    if files_for_delta:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            deltas = list(pool.map(compute_ring_delta, [fp for _, fp in files_for_delta]))
        for (idx, _), d in zip(files_for_delta, deltas):
            records[idx]["Delta_8MR_A"] = d

    df = pd.DataFrame(records)
    v0_map = {}
    for m_name in df["Model"].unique():
        sub = df[(df["Model"] == m_name) & (df["Pressure_GPa"] == 0.0)]
        if not sub.empty:
            v0_map[m_name] = float(sub.iloc[0]["Volume_A3"])
    df["V0_A3"] = df["Model"].map(v0_map)
    df["V_V0"] = df["Volume_A3"] / df["V0_A3"]
    return df.sort_values(["Model", "Pressure_GPa"]).reset_index(drop=True)


def main():
    out_dir = DATA_DIR / "T13_PST29_PWN"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(8, os.cpu_count() or 4)
    for branch in ["compression", "decompression", "min_energy"]:
        df = extract_branch(branch, n_workers)
        out_tsv = out_dir / f"T13_PWN_{branch}_models_vs_dft.tsv"
        df.to_csv(out_tsv, sep="\t", index=False)
        print(f"Wrote {out_tsv.name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
