#!/usr/bin/env python3
"""
Test 11: ZEO-5 (Extra-Large-Pore) Minimization for MACE-SiO2 (Fine-Tuned)
Performs two-stage BFGS (1e-3 eV/A) -> RFO (1e-4 eV/A) relaxation with FrechetCellFilter
under hydrostatic pressure P = 0.0 GPa (matching DFT reference).
"""

import sys
import os
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ase import units
from ase.io import read, write
from ase.optimize import BFGS, RFO
from ase.filters import FrechetCellFilter
import spglib

try:
    from mace.calculators import MACECalculator
except ImportError:
    MACECalculator = None

WORKDIR = Path(__file__).resolve().parent
BASE_DIR = WORKDIR.parents[2]

CANDIDATE_MODEL_PATHS = [
    Path("/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/zeolite.model"),
    Path("/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model"),
    BASE_DIR / "Models" / "zeolite.model",
    WORKDIR / "zeolite.model",
]

PRESSURES = [
    ("posit_00.00GPa",  0.00),
]


def resolve_model_path(custom_path=None):
    if custom_path:
        p = Path(custom_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified model path does not exist: {custom_path}")
    for p in CANDIDATE_MODEL_PATHS:
        if p.exists():
            return p
    return CANDIDATE_MODEL_PATHS[0]


def get_space_group(atoms, symprec=1e-2):
    try:
        cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if dataset is None:
            return "Unknown", 0
        num = getattr(dataset, "number", 0)
        intl = getattr(dataset, "international", "Unknown")
        return f"{intl} ({num})" if num > 0 else intl, num
    except Exception:
        return "Unknown", 0


def main():
    parser = argparse.ArgumentParser(description="ZEO-5 Optimization with MACE-SiO2")
    parser.add_argument("--model-path", type=str, default=None, help="Path to zeolite.model")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--no-skip", action="store_true", help="Force re-run even if outputs exist")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_path)
    print("=" * 80)
    print("Test 11: ZEO-5 Minimization Benchmark")
    print(f"Model:       MACE-SiO2 (Fine-Tuned)")
    print(f"Model Path:  {model_path}")
    print(f"Device:      {args.device}")
    print(f"Working Dir: {WORKDIR}")
    print("=" * 80)

    if MACECalculator is None:
        raise ImportError("mace is not installed. Please activate mace_env.")

    calc = MACECalculator(
        model_paths=str(model_path),
        device=args.device,
        default_dtype="float64",
        head="target_head",
    )

    structure_poscar = WORKDIR / "ZEO-5_POSCAR.vasp"
    structure_cif = WORKDIR / "ZEO-5.cif"

    if structure_cif.exists():
        input_file = structure_cif
    elif structure_poscar.exists():
        input_file = structure_poscar
    else:
        raise FileNotFoundError(f"Input structure file not found in {WORKDIR}")

    outputs_dir = WORKDIR / "outputs_optimization"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    summary_records = []

    for p_label, p_val_gpa in PRESSURES:
        p_dir = outputs_dir / p_label
        p_dir.mkdir(parents=True, exist_ok=True)

        opt_cif = p_dir / "optimized.cif"
        opt_xyz = p_dir / "optimized.xyz"
        traj_file = p_dir / "minimization.traj"
        log_bfgs = p_dir / "opt_bfgs.log"
        log_rfo = p_dir / "opt_rfo.log"

        print("\n" + "-" * 70)
        print(f"Target Pressure: {p_label} ({p_val_gpa:+.2f} GPa)")
        print("-" * 70)

        # Check existing converged result
        if not args.no_skip and opt_cif.exists() and opt_cif.stat().st_size > 0:
            print(f"  Existing converged structure found at {opt_cif.name}. Skipping optimization.")
            atoms_done = read(str(opt_cif))
            atoms_done.calc = calc
            e_tot = atoms_done.get_potential_energy()
            vol = atoms_done.get_volume()
            n_at = len(atoms_done)
            a, b, c, alpha, beta, gamma = atoms_done.cell.cellpar()
            fd_si = (96.0 / vol) * 1000.0
            sg_str, sg_num = get_space_group(atoms_done)

            summary_records.append({
                "Model": "MACE-SiO2",
                "Structure": "ZEO-5",
                "Pressure_Label": p_label,
                "Pressure_GPa": p_val_gpa,
                "Num_Atoms": n_at,
                "Total_Energy_eV": e_tot,
                "Energy_per_atom_eV": e_tot / n_at,
                "Volume_ang3": vol,
                "Volume_per_atom_ang3": vol / n_at,
                "FD_Si_T_per_1000ang3": fd_si,
                "a_ang": a,
                "b_ang": b,
                "c_ang": c,
                "alpha_deg": alpha,
                "beta_deg": beta,
                "gamma_deg": gamma,
                "Space_Group": sg_str,
                "Space_Group_Number": sg_num,
                "Status": "Converged (Existing)",
            })
            continue

        # Fresh optimization
        t0 = time.time()
        atoms = read(str(input_file))
        atoms.calc = calc

        pressure_scalar = p_val_gpa * units.GPa
        sf = FrechetCellFilter(atoms, scalar_pressure=pressure_scalar)

        # Stage 1: BFGS to 1e-3 eV/A
        print("  [Stage 1/2] BFGS optimization (target fmax = 1e-3 eV/A)...")
        opt_bfgs = BFGS(sf, trajectory=str(traj_file), logfile=str(log_bfgs))
        opt_bfgs.run(fmax=1e-3, steps=15000)

        # Stage 2: RFO to 1e-4 eV/A
        print("  [Stage 2/2] RFO refinement (target fmax = 1e-4 eV/A)...")
        opt_rfo = RFO(sf, trajectory=str(traj_file), logfile=str(log_rfo))
        opt_rfo.run(fmax=1e-4, steps=5000)

        dt = time.time() - t0

        e_final = atoms.get_potential_energy()
        vol_final = atoms.get_volume()
        n_at = len(atoms)
        a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
        fd_si = (96.0 / vol_final) * 1000.0
        sg_str, sg_num = get_space_group(atoms)

        write(str(opt_cif), atoms)
        write(str(opt_xyz), atoms)

        print(f"  Optimization completed in {dt:.1f} s")
        print(f"  Final Energy:       {e_final:.6f} eV ({e_final/n_at:.6f} eV/atom)")
        print(f"  Final Volume:       {vol_final:.2f} A^3 ({vol_final/n_at:.4f} A^3/atom)")
        print(f"  Framework Density:  {fd_si:.2f} Si/1000 A^3")
        print(f"  Cell: a={a:.3f}, b={b:.3f}, c={c:.3f}, alpha={alpha:.2f}, beta={beta:.2f}, gamma={gamma:.2f}")
        print(f"  Space Group:        {sg_str}")

        summary_records.append({
            "Model": "MACE-SiO2",
            "Structure": "ZEO-5",
            "Pressure_Label": p_label,
            "Pressure_GPa": p_val_gpa,
            "Num_Atoms": n_at,
            "Total_Energy_eV": e_final,
            "Energy_per_atom_eV": e_final / n_at,
            "Volume_ang3": vol_final,
            "Volume_per_atom_ang3": vol_final / n_at,
            "FD_Si_T_per_1000ang3": fd_si,
            "a_ang": a,
            "b_ang": b,
            "c_ang": c,
            "alpha_deg": alpha,
            "beta_deg": beta,
            "gamma_deg": gamma,
            "Space_Group": sg_str,
            "Space_Group_Number": sg_num,
            "Optimization_Time_s": round(dt, 2),
            "Status": "Converged",
        })

    summary_df = pd.DataFrame(summary_records)
    summary_tsv = outputs_dir / "summary_MACE-SiO2.tsv"
    summary_df.to_csv(summary_tsv, sep="\t", index=False)
    print("\n" + "=" * 80)
    print(f"Summary saved to: {summary_tsv}")
    print("=" * 80)


if __name__ == "__main__":
    main()
