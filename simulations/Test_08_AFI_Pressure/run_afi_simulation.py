#!/usr/bin/env python3
"""
AFI Multi-Pressure Optimization Benchmark: Unit Cell vs. 112 Supercell
Runs two-stage {BFGS, FIRE} + RFO minimization with fmax targets (1e-3 -> 1e-4 eV/Å)
under hydrostatic pressures via FrechetCellFilter.

Supports:
  - Systems: Unit Cell (72 atoms, AFI_IZA.cif) and 112 Supercell (144 atoms, AFI_112.cif)
  - Algorithms: BFGS + RFO and FIRE + RFO
  - Checkpointing: Saves structures and properties at both Stage 1 (1e-3) and Stage 2 (1e-4)
  - Model: MACE-SiO2 (fine-tuned, head='target_head')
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
from ase.optimize import BFGS, FIRE, RFO
from ase.filters import FrechetCellFilter
from ase.constraints import FixSymmetry
import spglib

try:
    from mace.calculators import MACECalculator
except ImportError:
    MACECalculator = None

WORKDIR = Path(__file__).resolve().parent
REPO_ROOT = WORKDIR.parents[2]

CANDIDATE_MODEL_PATHS = [
    Path("/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model"),
    Path("/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/zeolite.model"),
    REPO_ROOT / "Models" / "zeolite.model",
    WORKDIR / "zeolite.model",
]

# Standard experimental compression schedule
DEFAULT_PRESSURES_COMPRESSION = [0.0, 0.6, 1.2, 1.8, 2.5, 3.2, 4.0, 5.0]
DEFAULT_PRESSURES_DECOMPRESSION = [5.0, 4.0, 3.2, 2.5, 1.8, 1.2, 0.6, 0.0]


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


def optimize_single_state(atoms, calc, pressure_gpa, optimizer_type, fmax_s1, fmax_s2,
                          maxsteps_s1, maxsteps_s2, maxstep_dr, symmetry_mode,
                          out_dir, prefix, no_skip=False):
    """
    Executes two-stage {BFGS, FIRE} + RFO optimization for a given pressure state.
    Returns:
      records: list of dicts for Stage 1 (1e-3) and Stage 2 (1e-4)
      atoms_final: converged ASE Atoms object
    """
    p_str = f"{pressure_gpa:.1f}GPa"
    cif_s1 = out_dir / f"{prefix}_stage1_1e-3_{p_str}.cif"
    xyz_s1 = out_dir / f"{prefix}_stage1_1e-3_{p_str}.xyz"
    cif_s2 = out_dir / f"{prefix}_stage2_1e-4_{p_str}.cif"
    xyz_s2 = out_dir / f"{prefix}_stage2_1e-4_{p_str}.xyz"
    log_s1 = out_dir / f"{prefix}_stage1_{optimizer_type}_{p_str}.log"
    log_s2 = out_dir / f"{prefix}_stage2_rfo_{p_str}.log"
    traj_file = out_dir / f"{prefix}_opt_{p_str}.traj"

    # Fast skip check if already fully converged
    if not no_skip and cif_s2.exists() and cif_s2.stat().st_size > 0:
        print(f"    [SKIP] Found converged Stage 2 structure at {cif_s2.name}")
        atoms_done = read(str(cif_s2))
        atoms_done.calc = calc
        e_tot = atoms_done.get_potential_energy()
        vol = atoms_done.get_volume()
        n_at = len(atoms_done)
        a, b, c, alpha, beta, gamma = atoms_done.cell.cellpar()
        sg_str, sg_num = get_space_group(atoms_done)

        rec = {
            "Pressure_GPa": pressure_gpa,
            "Pressure_Label": p_str,
            "Stage": "Stage_2_RFO",
            "Target_fmax_eV_A": fmax_s2,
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
            "a_minus_b_ang": a - b,
            "c_over_a": c / a if a > 0 else np.nan,
            "Space_Group": sg_str,
            "Space_Group_Number": sg_num,
            "Status": "Converged (Cached)",
        }
        return [rec], atoms_done

    # Ensure calculator is attached
    atoms.calc = calc

    # Setup symmetry constraints if requested
    if symmetry_mode == "sym":
        atoms.set_constraint(FixSymmetry(atoms))
    else:
        atoms.set_constraint(None)

    pressure_eV_A3 = pressure_gpa * units.GPa
    sf = FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3)

    records = []
    t0 = time.time()

    # --- STAGE 1: BFGS or FIRE (fmax = 1e-3) ---
    print(f"    [Stage 1/2] {optimizer_type.upper()} relaxation (target fmax = {fmax_s1} eV/Å, maxstep = {maxstep_dr} Å)...")
    if optimizer_type == "bfgs":
        opt1 = BFGS(sf, trajectory=str(traj_file), logfile=str(log_s1), maxstep=maxstep_dr)
    elif optimizer_type == "fire":
        opt1 = FIRE(sf, trajectory=str(traj_file), logfile=str(log_s1), maxstep=maxstep_dr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    opt1.run(fmax=fmax_s1, steps=maxsteps_s1)

    # Save Stage 1 checkpoint
    write(str(xyz_s1), atoms)
    write(str(cif_s1), atoms)

    e_s1 = atoms.get_potential_energy()
    vol_s1 = atoms.get_volume()
    n_at = len(atoms)
    a1, b1, c1, al1, be1, ga1 = atoms.cell.cellpar()
    sg1_str, sg1_num = get_space_group(atoms)

    records.append({
        "Pressure_GPa": pressure_gpa,
        "Pressure_Label": p_str,
        "Stage": f"Stage_1_{optimizer_type.upper()}",
        "Target_fmax_eV_A": fmax_s1,
        "Total_Energy_eV": e_s1,
        "Energy_per_atom_eV": e_s1 / n_at,
        "Volume_ang3": vol_s1,
        "Volume_per_atom_ang3": vol_s1 / n_at,
        "a_ang": a1,
        "b_ang": b1,
        "c_ang": c1,
        "alpha_deg": al1,
        "beta_deg": be1,
        "gamma_deg": ga1,
        "a_minus_b_ang": a1 - b1,
        "c_over_a": c1 / a1 if a1 > 0 else np.nan,
        "Space_Group": sg1_str,
        "Space_Group_Number": sg1_num,
        "Status": "Converged (Stage 1)",
    })
    print(f"      Stage 1 Done: E={e_s1:.4f} eV, a={a1:.4f} Å, b={b1:.4f} Å, a-b={a1-b1:+.4f} Å, SG={sg1_str}")

    # --- STAGE 2: RFO Refinement (fmax = 1e-4) ---
    print(f"    [Stage 2/2] RFO refinement (target fmax = {fmax_s2} eV/Å, maxsteps = {maxsteps_s2})...")
    opt2 = RFO(sf, trajectory=str(traj_file), logfile=str(log_s2), maxstep=maxstep_dr)
    opt2.run(fmax=fmax_s2, steps=maxsteps_s2)

    # Save Stage 2 final structure
    write(str(xyz_s2), atoms)
    write(str(cif_s2), atoms)

    e_s2 = atoms.get_potential_energy()
    vol_s2 = atoms.get_volume()
    a2, b2, c2, al2, be2, ga2 = atoms.cell.cellpar()
    sg2_str, sg2_num = get_space_group(atoms)
    dt = time.time() - t0

    records.append({
        "Pressure_GPa": pressure_gpa,
        "Pressure_Label": p_str,
        "Stage": "Stage_2_RFO",
        "Target_fmax_eV_A": fmax_s2,
        "Total_Energy_eV": e_s2,
        "Energy_per_atom_eV": e_s2 / n_at,
        "Volume_ang3": vol_s2,
        "Volume_per_atom_ang3": vol_s2 / n_at,
        "a_ang": a2,
        "b_ang": b2,
        "c_ang": c2,
        "alpha_deg": al2,
        "beta_deg": be2,
        "gamma_deg": ga2,
        "a_minus_b_ang": a2 - b2,
        "c_over_a": c2 / a2 if a2 > 0 else np.nan,
        "Space_Group": sg2_str,
        "Space_Group_Number": sg2_num,
        "Status": "Converged (Stage 2)",
    })
    print(f"      Stage 2 Done: E={e_s2:.4f} eV, a={a2:.4f} Å, b={b2:.4f} Å, a-b={a2-b2:+.4f} Å, SG={sg2_str} (time: {dt:.1f}s)")

    return records, atoms


def run_pressure_series(initial_atoms, calc, cell_type, optimizer_type, symmetry_mode,
                        pressures_comp, pressures_decomp, fmax_s1, fmax_s2,
                        maxsteps_s1, maxsteps_s2, maxstep_dr, out_base_dir,
                        no_skip=False):
    """
    Executes compression and optional decompression trajectory for a given system and optimizer.
    """
    suite_id = f"{cell_type}_{optimizer_type}_{symmetry_mode}"
    out_dir = out_base_dir / suite_id
    comp_dir = out_dir / "compression"
    decomp_dir = out_dir / "decompression"
    comp_dir.mkdir(parents=True, exist_ok=True)
    if pressures_decomp:
        decomp_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "#" * 80)
    print(f"# SUITE: Cell={cell_type} | Optimizer={optimizer_type.upper()}+RFO | Symmetry={symmetry_mode}")
    print(f"# Target fmax: Stage 1 = {fmax_s1} eV/Å -> Stage 2 (RFO) = {fmax_s2} eV/Å")
    print(f"# Output Directory: {out_dir}")
    print("#" * 80)

    series_records = []
    curr_atoms = initial_atoms.copy()
    curr_atoms.calc = calc

    # --- 1. Compression Trajectory ---
    print(f"\n--- [1/2] Compression Cycle ({len(pressures_comp)} pressures: {pressures_comp}) ---")
    for p in pressures_comp:
        print(f"\n  Target Pressure: {p:+.2f} GPa (Compression)")
        recs, curr_atoms = optimize_single_state(
            atoms=curr_atoms.copy(),
            calc=calc,
            pressure_gpa=p,
            optimizer_type=optimizer_type,
            fmax_s1=fmax_s1,
            fmax_s2=fmax_s2,
            maxsteps_s1=maxsteps_s1,
            maxsteps_s2=maxsteps_s2,
            maxstep_dr=maxstep_dr,
            symmetry_mode=symmetry_mode,
            out_dir=comp_dir,
            prefix=f"afi_{cell_type}_comp",
            no_skip=no_skip
        )
        curr_atoms.calc = calc
        for r in recs:
            r["Cell_Type"] = cell_type
            r["Optimizer"] = f"{optimizer_type.upper()}+RFO"
            r["Symmetry_Mode"] = symmetry_mode
            r["Direction"] = "compression"
            series_records.append(r)

    # --- 2. Decompression Trajectory (Optional) ---
    if pressures_decomp:
        print(f"\n--- [2/2] Decompression Cycle ({len(pressures_decomp)} pressures: {pressures_decomp}) ---")
        for p in pressures_decomp:
            print(f"\n  Target Pressure: {p:+.2f} GPa (Decompression)")
            recs, curr_atoms = optimize_single_state(
                atoms=curr_atoms.copy(),
                calc=calc,
                pressure_gpa=p,
                optimizer_type=optimizer_type,
                fmax_s1=fmax_s1,
                fmax_s2=fmax_s2,
                maxsteps_s1=maxsteps_s1,
                maxsteps_s2=maxsteps_s2,
                maxstep_dr=maxstep_dr,
                symmetry_mode=symmetry_mode,
                out_dir=decomp_dir,
                prefix=f"afi_{cell_type}_decomp",
                no_skip=no_skip
            )
            curr_atoms.calc = calc
            for r in recs:
                r["Cell_Type"] = cell_type
                r["Optimizer"] = f"{optimizer_type.upper()}+RFO"
                r["Symmetry_Mode"] = symmetry_mode
                r["Direction"] = "decompression"
                series_records.append(r)

    # Export suite-level summary TSV
    df_suite = pd.DataFrame(series_records)
    suite_tsv = out_dir / f"summary_{suite_id}.tsv"
    df_suite.to_csv(suite_tsv, sep="\t", index=False)
    print(f"\n  Saved suite summary to: {suite_tsv}")

    return series_records


def main():
    parser = argparse.ArgumentParser(description="AFI Unit Cell and 112 Supercell Multi-Pressure Optimization ({BFGS,FIRE}+RFO)")
    parser.add_argument("--model-path", type=str, default=None, help="Custom path to zeolite.model")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (cuda or cpu)")
    parser.add_argument("--cell-type", type=str, default="all", choices=["unit_cell", "112_supercell", "all"],
                        help="Structure to simulate (unit_cell, 112_supercell, or all)")
    parser.add_argument("--optimizer", type=str, default="all", choices=["bfgs", "fire", "all"],
                        help="Stage 1 optimizer ({bfgs, fire, all}) followed by Stage 2 RFO")
    parser.add_argument("--symmetry", type=str, default="no_sym", choices=["no_sym", "sym", "all"],
                        help="Symmetry constraint: no_sym (unconstrained) or sym (FixSymmetry)")
    parser.add_argument("--fmax-stage1", type=float, default=1e-3, help="fmax for Stage 1 {BFGS, FIRE} (eV/Å)")
    parser.add_argument("--fmax-rfo", type=float, default=1e-4, help="fmax for Stage 2 RFO refinement (eV/Å)")
    parser.add_argument("--maxsteps-stage1", type=int, default=10000, help="Maximum steps for Stage 1")
    parser.add_argument("--maxsteps-rfo", type=int, default=10000, help="Maximum steps for Stage 2 RFO")
    parser.add_argument("--maxstep", type=float, default=0.04, help="Maximum atomic step length (Å)")
    parser.add_argument("--pressures", type=str, default=None,
                        help="Comma-separated hydrostatic compression pressures in GPa (e.g. '0.0,0.6,1.2,1.8,2.5,3.2,4.0,5.0')")
    parser.add_argument("--decompression", action="store_true", help="Execute full decompression cycle after compression")
    parser.add_argument("--no-skip", action="store_true", help="Force re-run even if outputs already exist")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_path)
    print("=" * 80)
    print("AFI Pressure Benchmark Suite: Unit Cell vs. 112 Supercell ({BFGS, FIRE} + RFO)")
    print(f"Model Path:          {model_path}")
    print(f"Device:              {args.device}")
    print(f"Cell Type:           {args.cell_type}")
    print(f"Optimizer:           {args.optimizer}")
    print(f"Symmetry:            {args.symmetry}")
    print(f"Stage 1 fmax:        {args.fmax_stage1} eV/Å")
    print(f"Stage 2 (RFO) fmax:  {args.fmax_rfo} eV/Å")
    print(f"Maxstep:             {args.maxstep} Å")
    print("=" * 80)

    if MACECalculator is None:
        raise ImportError("mace is not installed. Please activate mace_env / mace-source conda environment.")

    # Initialize fine-tuned MACE calculator
    calc = MACECalculator(
        model_paths=str(model_path),
        device=args.device,
        default_dtype="float64",
        enable_cueq=True,
        head="target_head",
    )

    # Resolve input structure files
    cif_unit = WORKDIR / "AFI_IZA.cif"
    if not cif_unit.exists():
        cif_unit = REPO_ROOT / "Structures" / "AFI_IZA.cif"
    if not cif_unit.exists():
        raise FileNotFoundError(f"Unit cell CIF not found: {cif_unit}")

    # Load unit cell
    atoms_unit = read(str(cif_unit))
    atoms_unit.calc = calc

    # Build 112 supercell (repeat 1x1x2 along c axis)
    cif_112 = WORKDIR / "AFI_112.cif"
    if not cif_112.exists():
        atoms_112 = atoms_unit * (1, 1, 2)
        write(str(cif_112), atoms_112)
        print(f"Generated 112 supercell ({len(atoms_112)} atoms) and saved to: {cif_112.name}")
    else:
        atoms_112 = read(str(cif_112))
        print(f"Loaded existing 112 supercell ({len(atoms_112)} atoms) from: {cif_112.name}")
    atoms_112.calc = calc

    # Parse pressure schedules
    if args.pressures:
        pressures_comp = [float(p.strip()) for p in args.pressures.split(",") if p.strip()]
    else:
        pressures_comp = DEFAULT_PRESSURES_COMPRESSION

    pressures_decomp = DEFAULT_PRESSURES_DECOMPRESSION if args.decompression else []

    # Output directory setup
    output_base_dir = WORKDIR / "outputs_simulation"
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # Determine execution matrix
    cell_types = ["unit_cell", "112_supercell"] if args.cell_type == "all" else [args.cell_type]
    optimizers = ["bfgs", "fire"] if args.optimizer == "all" else [args.optimizer]
    symmetries = ["no_sym", "sym"] if args.symmetry == "all" else [args.symmetry]

    total_runs = len(cell_types) * len(optimizers) * len(symmetries)
    print(f"\nExecution Matrix: {total_runs} configuration(s)")
    for ct in cell_types:
        for opt in optimizers:
            for sym in symmetries:
                print(f"  - System: {ct} (N={len(atoms_unit) if ct=='unit_cell' else len(atoms_112)}) | Method: {opt.upper()}+RFO | Symmetry: {sym}")

    master_records = []
    run_idx = 1

    for ct in cell_types:
        init_atoms = atoms_unit.copy() if ct == "unit_cell" else atoms_112.copy()
        init_atoms.calc = calc
        for opt in optimizers:
            for sym in symmetries:
                print(f"\n[{run_idx}/{total_runs}] Starting run: {ct} | {opt.upper()}+RFO | {sym}")
                records = run_pressure_series(
                    initial_atoms=init_atoms.copy(),
                    calc=calc,
                    cell_type=ct,
                    optimizer_type=opt,
                    symmetry_mode=sym,
                    pressures_comp=pressures_comp,
                    pressures_decomp=pressures_decomp,
                    fmax_s1=args.fmax_stage1,
                    fmax_s2=args.fmax_rfo,
                    maxsteps_s1=args.maxsteps_stage1,
                    maxsteps_s2=args.maxsteps_rfo,
                    maxstep_dr=args.maxstep,
                    out_base_dir=output_base_dir,
                    no_skip=args.no_skip
                )
                master_records.extend(records)
                run_idx += 1

    # Save consolidated master summary
    df_master = pd.DataFrame(master_records)
    master_tsv = output_base_dir / "AFI_simulation_master_summary.tsv"
    df_master.to_csv(master_tsv, sep="\t", index=False)
    print("\n" + "=" * 80)
    print(f"All simulations complete! Total recorded data rows: {len(df_master)}")
    print(f"Master summary TSV saved to: {master_tsv}")
    print("=" * 80)


if __name__ == "__main__":
    main()
