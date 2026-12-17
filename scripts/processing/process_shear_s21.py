#!/usr/bin/env python3
"""
Process Test S21 shear stiffness (single-point vs relaxed) across Trigonal, Tetragonal,
and Hexagonal pure-silica zeolites.

Reads:
  - raw/dft/shear_prove/{trigonal,tetragonal,hexagonal}_prove_{sp,min}/

Writes (to data/shear_S21/):
  - converged_structures_audit.tsv
  - prove_sp_vs_min_master_comparison.tsv
  - prove_sp_vs_min_master_comparison.csv
"""

import re
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from ase.neighborlist import NeighborList

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

SYSTEMS = [
    ("Trigonal", "trigonal_prove_sp", "trigonal_prove_min"),
    ("Tetragonal", "tetragonal_prove_sp", "tetragonal_prove_min"),
    ("Hexagonal", "hexagonal_prove_sp", "hexagonal_prove_min"),
]


def parse_eps(folder_name: str):
    m = re.search(r"eps_([+-]?[\d.]+)", folder_name)
    return float(m.group(1)) if m else np.nan


def parse_outcar(outcar_path: Path):
    energy = np.nan
    fmax = fmean = np.nan
    try:
        at = ase.io.read(str(outcar_path), format="vasp-out", index=-1)
        energy = float(at.get_potential_energy())
        forces = np.linalg.norm(at.get_forces(), axis=1)
        fmax = float(np.max(forces))
        fmean = float(np.mean(forces))
    except Exception:
        with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "free  energy   TOTEN" in line:
                    energy = float(line.split()[4])
    return energy, fmax, fmean


def get_sg(atoms, symprec: float):
    if not HAS_SPGLIB:
        return 0, "Unknown"
    try:
        ds = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers()),
            symprec=symprec,
        )
        if ds is None:
            return 0, "Unknown"
        return int(getattr(ds, "number", 0)), str(getattr(ds, "international", "Unknown"))
    except Exception:
        return 0, "Unknown"


def fit_parabolic_stiffness(eps_arr, e_arr, l_char):
    """Fit E(x) = a * x^2 + b * x + c where x = eps * l_char (Angstrom); k = 2 * a."""
    order = np.argsort(eps_arr)
    eps = np.asarray(eps_arr)[order]
    e = np.asarray(e_arr)[order]
    x = eps * l_char
    coeffs = np.polyfit(x, e, 2)
    a, b, c = coeffs
    pred = np.polyval(coeffs, x)
    ss_tot = np.sum((e - e.mean()) ** 2)
    r2 = 1.0 - np.sum((e - pred) ** 2) / ss_tot if ss_tot > 0 else np.nan
    k = 2.0 * a
    x0 = -b / (2.0 * a) if a != 0 else np.nan
    return float(k), float(x0), float(r2)


def main():
    out_dir = DATA_DIR / "shear_S21"
    out_dir.mkdir(parents=True, exist_ok=True)
    prove_root = RAW_DIR / "dft" / "shear_prove"

    audit_rows = []
    master_rows = []

    for sys_name, sp_name, min_name in SYSTEMS:
        sp_dir = prove_root / sp_name
        min_dir = prove_root / min_name
        sp_zeos = {d.name for d in sp_dir.iterdir() if d.is_dir()} if sp_dir.exists() else set()
        min_zeos = {d.name for d in min_dir.iterdir() if d.is_dir()} if min_dir.exists() else set()
        for zeo in sorted(sp_zeos | min_zeos):
            z_min_dir = min_dir / zeo
            z_sp_dir = sp_dir / zeo

            sp_pts = []
            min_pts = []
            n_atoms = n_si = 0
            l_char = np.nan
            spg_num_ref, spg_sym_ref = 0, "Unknown"

            # Single-point sweep
            if z_sp_dir.exists():
                for d in sorted(z_sp_dir.glob("dist_*")):
                    eps = parse_eps(d.name)
                    outcar = d / "OUTCAR"
                    poscar = d / "POSCAR"
                    if not outcar.exists():
                        continue
                    e_tot, _, _ = parse_outcar(outcar)
                    if poscar.exists():
                        at = ase.io.read(str(poscar))
                        if n_atoms == 0:
                            n_atoms = len(at)
                            n_si = sum(1 for s in at.get_chemical_symbols() if s == "Si")
                            spg_num_ref, spg_sym_ref = get_sg(at, 1e-2)
                        if np.isnan(l_char):
                            l_char = float(np.mean(at.get_cell().lengths()[:2]))
                    if not np.isnan(e_tot):
                        sp_pts.append((eps, e_tot))

                    # Relaxed sweep + audit
            for d in ([] if not z_min_dir.exists() else sorted(z_min_dir.glob("dist_*"))):
                eps = parse_eps(d.name)
                outcar = d / "SIMU_final" / "OUTCAR"
                contcar = d / "SIMU_final" / "CONTCAR"
                poscar = d / "SIMU_final" / "POSCAR"
                if not outcar.exists():
                    outcar = d / "OUTCAR"
                if not contcar.exists():
                    contcar = d / "CONTCAR"
                if not poscar.exists():
                    poscar = d / "POSCAR"
                if not outcar.exists() or not contcar.exists():
                    continue
                e_tot, fmax, fmean = parse_outcar(outcar)
                at = ase.io.read(str(contcar))
                n_atoms = len(at)
                syms = at.get_chemical_symbols()
                n_si = sum(1 for s in syms if s == "Si")
                n_o = n_atoms - n_si
                if np.isnan(l_char):
                    l_char = float(np.mean(at.get_cell().lengths()[:2]))
                sg1e2_num, sg1e2_sym = get_sg(at, 1e-2)
                sg1e3_num, sg1e3_sym = get_sg(at, 1e-3)
                if eps == 0.0:
                    spg_num_ref, spg_sym_ref = sg1e2_num, sg1e2_sym

                # Si-O bond & O-Si-O stats
                nl = NeighborList([1.05] * n_atoms, self_interaction=False, bothways=True)
                nl.update(at)
                pos = at.get_positions()
                cell = at.get_cell()
                sio_dists, osio_angs, si_coords, o_coords = [], [], [], []
                for idx_a, s in enumerate(syms):
                    nbrs, offs = nl.get_neighbors(idx_a)
                    valid = []
                    for j, off in zip(nbrs, offs):
                        if syms[j] != s:
                            d_ij = np.linalg.norm(pos[idx_a] - (pos[j] + np.dot(off, cell)))
                            if d_ij < 2.1:
                                valid.append(pos[j] + np.dot(off, cell))
                                if s == "Si":
                                    sio_dists.append(d_ij)
                    if s == "Si":
                        si_coords.append(len(valid))
                        for a_i in range(len(valid)):
                            for b_i in range(a_i + 1, len(valid)):
                                v1 = valid[a_i] - pos[idx_a]
                                v2 = valid[b_i] - pos[idx_a]
                                osio_angs.append(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
                    else:
                        o_coords.append(len(valid))

                if not np.isnan(e_tot):
                    min_pts.append((eps, e_tot))

                audit_rows.append(
                    {
                        "System": sys_name,
                        "Zeolite": zeo,
                        "Distortion_Folder": d.name,
                        "Epsilon": eps,
                        "N_Atoms": n_atoms,
                        "N_Si": n_si,
                        "N_O": n_o,
                        "Energy_eV": e_tot,
                        "f_max_eV_A": fmax,
                        "f_mean_eV_A": fmean,
                        "Force_Converged_0_01": bool(fmax <= 0.01) if not np.isnan(fmax) else False,
                        "Force_Converged_0_02": bool(fmax <= 0.02) if not np.isnan(fmax) else False,
                        "Relaxed_SPG_Num_1e3": sg1e3_num,
                        "Relaxed_SPG_Sym_1e3": sg1e3_sym,
                        "Relaxed_SPG_Num_1e2": sg1e2_num,
                        "Relaxed_SPG_Sym_1e2": sg1e2_sym,
                        "Si_Coord_All_4": all(c == 4 for c in si_coords),
                        "O_Coord_All_2": all(c == 2 for c in o_coords),
                        "Si_O_Mean_Dist_A": float(np.mean(sio_dists)) if sio_dists else np.nan,
                        "O_Si_O_Mean_Deg": float(np.mean(osio_angs)) if osio_angs else np.nan,
                        "Audit_Status": "Passed" if (all(c == 4 for c in si_coords) and all(c == 2 for c in o_coords)) else "Check",
                    }
                )

            if len(sp_pts) >= 3 and not np.isnan(l_char):
                k_sp, x0_sp, r2_sp = fit_parabolic_stiffness([p[0] for p in sp_pts], [p[1] for p in sp_pts], l_char)
                fitted_both = len(min_pts) >= 3
                if fitted_both:
                    k_min, x0_min, r2_min = fit_parabolic_stiffness([p[0] for p in min_pts], [p[1] for p in min_pts], l_char)
                else:
                    k_min = x0_min = r2_min = np.nan
                master_rows.append(
                    {
                        "System": sys_name,
                        "Zeolite": zeo,
                        "SpaceGroup_Num": spg_num_ref,
                        "SpaceGroup_Sym": spg_sym_ref,
                        "N_Atoms": n_atoms,
                        "N_Si": n_si,
                        "N_Points_SP": len(sp_pts),
                        "N_Points_MIN": len(min_pts),
                        "k_sp_eV_A2": k_sp,
                        "k_sp_meV_atom_A2": (k_sp * 1000.0) / n_atoms if n_atoms else np.nan,
                        "x0_sp_A": x0_sp,
                        "R2_sp": r2_sp,
                        "k_min_eV_A2": k_min,
                        "k_meV_atom_A2": (k_min * 1000.0) / n_atoms if (n_atoms and fitted_both) else np.nan,
                        "x0_min_A": x0_min,
                        "R2_min": r2_min,
                        "Softening_Ratio": (k_min / k_sp) if (fitted_both and k_sp != 0) else np.nan,
                        "Fitted_Both": fitted_both,
                        "Status": "Fitted Both" if fitted_both else "SP Only",
                    }
                )

    pd.DataFrame(audit_rows).to_csv(out_dir / "converged_structures_audit.tsv", sep="\t", index=False)
    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(out_dir / "prove_sp_vs_min_master_comparison.tsv", sep="\t", index=False)
    df_master.to_csv(out_dir / "prove_sp_vs_min_master_comparison.csv", index=False)
    print(f"Wrote converged_structures_audit.tsv ({len(audit_rows)} rows) & prove_sp_vs_min_master_comparison.{{tsv,csv}} ({len(df_master)} rows)")


if __name__ == "__main__":
    main()
