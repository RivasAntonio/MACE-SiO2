#!/usr/bin/env python3
"""
Test 05: RHO Multi-Pressure Optimization (Canonical Template).
Performs sequential compression (0.0 -> 2.0 GPa) and decompression (2.0 -> 0.0 GPa).

Protocol:
  1. Starting structure: RHO_IZA.cif (Im-3m, 144 atoms: 48 Si, 96 O).
  2. No atomic rattling applied to starting structure (pristine unperturbed geometry).
  3. Sequential structure propagation using the previous successfully converged pressure point.
  4. Two-stage optimization with FrechetCellFilter:
     - Stage 1: FIRE (fmax <= 0.001 eV/Å, maxstep = 0.04 Å)
     - Stage 2: RFO (fmax <= 0.0001 eV/Å, maxstep = 0.04 Å)
  5. Optimization trajectories (.traj), logfiles (.log), and final optimized CIF and extxyz saved per pressure.
  6. Robust restartability: reads existing .csv or .tsv summaries, skipping already converged pressure calculations.
  7. Minimum-energy ground-state envelope extraction (comparing compression vs decompression point-by-point).
  8. All results saved to pandas-friendly CSV and TSV files.
"""

import sys
import os
import shutil
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ase import units
from ase.io import read, write
from ase.optimize.fire import FIRE
from ase.optimize.rfo import RFO
from ase.filters import FrechetCellFilter
import spglib

try:
    from mace.calculators import MACECalculator
except ImportError:
    MACECalculator = None

try:
    from deepmd.calculator import DP
except ImportError:
    DP = None

WORKDIR = Path(__file__).resolve().parent
REPO_ROOT = WORKDIR.parents[2]

CANDIDATE_MODEL_PATHS = [
    Path("/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model"),
    Path("/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/zeolite.model"),
    REPO_ROOT / "Models" / "zeolite.model",
    WORKDIR / "zeolite.model",
    Path("zeolite.model"),
]

# Standard pressure schedule: 0.0 to 2.0 GPa in 0.1 GPa increments
DEFAULT_PRESSURES_COMPRESSION = [round(p, 2) for p in np.arange(0.0, 2.05, 0.1)]
DEFAULT_PRESSURES_DECOMPRESSION = [round(p, 2) for p in np.arange(2.0, -0.05, -0.1)]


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


def resolve_structure_path(custom_path=None):
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))
    candidates.extend([
        WORKDIR / "RHO_IZA.cif",
        Path("RHO_IZA.cif"),
        WORKDIR / "Structures" / "RHO_IZA.cif",
        REPO_ROOT / "Structures" / "RHO_IZA.cif",
        Path("./Structures/RHO_IZA.cif"),
        Path("../Structures/RHO_IZA.cif"),
        Path("../../Structures/RHO_IZA.cif"),
        WORKDIR / "RHO_I3m3.cif",
        Path("RHO_I3m3.cif"),
    ])
    for c in candidates:
        if c and c.exists():
            return c.resolve()
    searched = [str(c) for c in candidates if c]
    raise FileNotFoundError(f"Starting structure RHO_IZA.cif not found. Searched:\n  " + "\n  ".join(searched))


def load_existing_summary(summary_dir, branch):
    for fname in [f"RHO_{branch}_summary.csv", f"RHO_{branch}_summary.tsv"]:
        p = summary_dir / fname
        if p.exists() and p.stat().st_size > 0:
            try:
                sep = "\t" if fname.endswith(".tsv") else ","
                df = pd.read_csv(p, sep=sep)
                if not df.empty:
                    return df
            except Exception:
                pass
    return pd.DataFrame()


def is_row_converged(row_series):
    status = str(row_series.get("Final_Convergence_Status", "")).strip()
    if not status or status.lower() == "nan":
        status = str(row_series.get("Status", "")).strip()
    return status.lower() in ["converged", "converged (existing)"]


def get_space_group(atoms, symprec=1e-2):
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


def compute_metrics(atoms, pressure_gpa, direction, model_name, nsteps1, nsteps2, is_converged):
    """Computes all required thermodynamic, force, stress deviation, and symmetry metrics."""
    vol = float(atoms.get_volume())
    cellpar = atoms.cell.cellpar()
    a, b, c, alpha, beta, gamma = [float(v) for v in cellpar]
    n_at = len(atoms)

    n_si = sum(1 for sym in atoms.get_chemical_symbols() if sym == "Si")
    fd_si = (n_si / vol) * 1000.0 if vol > 0 else np.nan

    # Energies and Enthalpy H = E + P*V
    e_tot = float(atoms.get_potential_energy())
    p_eV_A3 = float(pressure_gpa) * units.GPa
    h_tot = e_tot + p_eV_A3 * vol

    # Atomic forces
    forces = atoms.get_forces()
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))

    # Stress tensor & maximum stress deviation from target hydrostatic pressure
    stress_eV_A3 = atoms.get_stress(voigt=True)  # [xx, yy, zz, yz, xz, xy]
    stress_GPa = np.asarray(stress_eV_A3, dtype=float) / units.GPa
    target_stress_GPa = np.array([-pressure_gpa, -pressure_gpa, -pressure_gpa, 0.0, 0.0, 0.0], dtype=float)
    stress_dev_GPa = np.abs(stress_GPa - target_stress_GPa)
    max_stress_dev_GPa = float(np.max(stress_dev_GPa))

    # Space group
    sg_label, sg_num, sg_sym = get_space_group(atoms)
    p_str = f"{abs(pressure_gpa):.1f}GPa"

    conv_status = "Converged" if is_converged else "Failed"

    rec = {
        "Model": model_name,
        "Structure": "RHO",
        "Direction": direction,
        "Pressure_GPa": round(float(pressure_gpa), 2),
        "Pressure_Label": p_str,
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
        "Max_Atomic_Force_eV_per_ang": max_force,
        "Max_Stress_Deviation_GPa": max_stress_dev_GPa,
        "Stress_Tensor_GPa": list(np.round(stress_GPa, 6)),
        "Stress_xx_GPa": float(stress_GPa[0]),
        "Stress_yy_GPa": float(stress_GPa[1]),
        "Stress_zz_GPa": float(stress_GPa[2]),
        "Stress_yz_GPa": float(stress_GPa[3]),
        "Stress_xz_GPa": float(stress_GPa[4]),
        "Stress_xy_GPa": float(stress_GPa[5]),
        "Space_Group": sg_label,
        "Space_Group_Number": sg_num,
        "Space_Group_Symbol": sg_sym,
        "Number_of_FIRE_steps": int(nsteps1),
        "Number_of_RFO_steps": int(nsteps2),
        "Final_Convergence_Status": conv_status,
        "Status": conv_status,
    }
    return rec


def optimize_single_state(atoms, calc, pressure_gpa, direction,
                          fmax_fire, fmax_rfo, maxsteps_fire, maxsteps_rfo,
                          maxstep_dr, out_dir, model_name="MACE-SiO2"):
    """
    Executes Stage 1 FIRE pre-optimization (fmax <= 0.001 eV/Å) followed by
    Stage 2 RFO refinement (fmax <= 0.0001 eV/Å) using FrechetCellFilter.
    Saves trajectories and logs for each stage.
    """
    p_str = f"{abs(pressure_gpa):.1f}GPa"
    cif_out = out_dir / f"optimized_{p_str}.cif"
    xyz_out = out_dir / f"optimized_{p_str}.xyz"
    log_fire = out_dir / f"optimization_fire_{p_str}.log"
    log_rfo = out_dir / f"optimization_rfo_{p_str}.log"
    traj_fire = out_dir / f"optimization_fire_{p_str}.traj"
    traj_rfo = out_dir / f"optimization_rfo_{p_str}.traj"

    atoms.calc = calc
    scalar_p = float(pressure_gpa) * units.GPa

    t0 = time.time()
    print(f"\n[{direction.upper()}] Starting optimization at P = {pressure_gpa:.1f} GPa ({p_str})...")

    # --- Stage 1: FIRE ---
    print(f"  Stage 1 (FIRE):  Target fmax = {fmax_fire} eV/Å (maxsteps = {maxsteps_fire}, maxstep = {maxstep_dr} Å)")
    print(f"                   Logfile: {log_fire.name} | Trajectory: {traj_fire.name}")
    cell_filter1 = FrechetCellFilter(atoms, scalar_pressure=scalar_p)
    opt1 = FIRE(cell_filter1, maxstep=maxstep_dr, logfile=str(log_fire), trajectory=str(traj_fire))
    opt1.run(fmax=fmax_fire, steps=maxsteps_fire)
    conv1 = bool(opt1.converged())
    nsteps1 = opt1.nsteps
    print(f"    FIRE finished in {nsteps1} steps. Stage 1 satisfied: {conv1}")

    # --- Stage 2: RFO ---
    print(f"  Stage 2 (RFO):   Target fmax = {fmax_rfo} eV/Å (maxsteps = {maxsteps_rfo}, maxstep = {maxstep_dr} Å)")
    print(f"                   Logfile: {log_rfo.name} | Trajectory: {traj_rfo.name}")
    cell_filter2 = FrechetCellFilter(atoms, scalar_pressure=scalar_p)
    opt2 = RFO(cell_filter2, maxstep=maxstep_dr, logfile=str(log_rfo), trajectory=str(traj_rfo))
    opt2.run(fmax=fmax_rfo, steps=maxsteps_rfo)
    conv2 = bool(opt2.converged())
    nsteps2 = opt2.nsteps
    print(f"    RFO finished in {nsteps2} steps. Stage 2 converged: {conv2}")

    t_elapsed = time.time() - t0
    # Final precision convergence is determined by Stage 2 RFO
    is_converged = bool(conv2)

    # Compute metrics on final state
    atoms.calc = calc
    rec = compute_metrics(atoms, pressure_gpa, direction, model_name, nsteps1, nsteps2, is_converged)
    rec["Optimization_Time_s"] = t_elapsed

    if is_converged:
        # Save final structure in both CIF and extxyz formats
        write(str(cif_out), atoms)
        write(str(xyz_out), atoms, format="extxyz")
        print(f"  Convergence achieved in {t_elapsed:.1f}s!")
        print(f"  Saved: {cif_out.name} and {xyz_out.name}")
        print(f"  Volume = {rec['Volume_ang3']:.2f} Å³, a = {rec['a_ang']:.3f} Å, Space Group = {rec['Space_Group']}")
        return rec, atoms.copy()
    else:
        print(f"  ERROR: Optimization failed to reach convergence threshold at P = {pressure_gpa:.1f} GPa!")
        print(f"  Stage 1 (FIRE): {conv1} | Stage 2 (RFO): {conv2}")
        return rec, None


def run_pressure_branch(direction, pressures, initial_atoms, calc, out_dir, model_name,
                       fmax_fire, fmax_rfo, maxsteps_fire, maxsteps_rfo, maxstep_dr):
    """
    Executes a sequential pressure sweep (compression or decompression) with restartability.
    Propagates the previous successfully converged structure with no rattling during propagation.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"RHO_{direction}_summary.csv"
    tsv_path = out_dir / f"RHO_{direction}_summary.tsv"

    records = []
    existing_df = load_existing_summary(out_dir, direction)
    last_converged_atoms = initial_atoms.copy() if initial_atoms is not None else None

    for p in pressures:
        p_str = f"{abs(p):.1f}GPa"
        cif_out = out_dir / f"optimized_{p_str}.cif"
        xyz_out = out_dir / f"optimized_{p_str}.xyz"

        # Check restartability: existing converged result
        if (cif_out.exists() or xyz_out.exists()) and not existing_df.empty:
            matching = existing_df[np.isclose(existing_df["Pressure_GPa"], p)]
            if not matching.empty and is_row_converged(matching.iloc[0]):
                rec = matching.iloc[0].to_dict()
                records.append(rec)
                try:
                    src_file = cif_out if cif_out.exists() else xyz_out
                    last_converged_atoms = read(str(src_file))
                    last_converged_atoms.calc = calc
                    # Ensure both .cif and .xyz are synchronized on disk
                    if not cif_out.exists():
                        write(str(cif_out), last_converged_atoms)
                    if not xyz_out.exists():
                        write(str(xyz_out), last_converged_atoms, format="extxyz")
                    print(f"  [{direction.upper()}] P = {p:.1f} GPa ({p_str}) already converged. Loaded and skipping.")
                    continue
                except Exception as e:
                    print(f"  Warning: Could not read existing structure for P = {p:.1f} GPa ({e}), will re-optimize.")

        if last_converged_atoms is None:
            raise RuntimeError(f"Cannot optimize at P = {p:.1f} GPa: no valid starting structure available.")

        current_atoms = last_converged_atoms.copy()
        current_atoms.calc = calc

        rec, opt_atoms = optimize_single_state(
            atoms=current_atoms,
            calc=calc,
            pressure_gpa=p,
            direction=direction,
            fmax_fire=fmax_fire,
            fmax_rfo=fmax_rfo,
            maxsteps_fire=maxsteps_fire,
            maxsteps_rfo=maxsteps_rfo,
            maxstep_dr=maxstep_dr,
            out_dir=out_dir,
            model_name=model_name
        )
        records.append(rec)

        # Flush to CSV & TSV immediately so progress is never lost
        df_current = pd.DataFrame(records)
        df_current.to_csv(csv_path, index=False)
        df_current.to_csv(tsv_path, sep="\t", index=False)

        if opt_atoms is not None:
            last_converged_atoms = opt_atoms.copy()
            last_converged_atoms.calc = calc
        else:
            print(f"  WARNING: Halting sequential propagation at {p:.1f} GPa due to non-convergence.")
            break

    return records, last_converged_atoms


def extract_min_energy_envelope(comp_dir, decomp_dir, output_dir, model_name="MACE-SiO2"):
    """
    Extracts the minimum-energy ground-state envelope by comparing enthalpy (H = E + PV)
    at each pressure point between compression and decompression states.
    Copies winning structures with positive clean pressure labels (optimized_0.0GPa.cif/xyz).
    """
    print("\n" + "=" * 80)
    print("Extracting Minimum-Energy Ground-State Envelope (Compression vs. Decompression)")
    print("=" * 80)

    df_comp = load_existing_summary(comp_dir, "compression")
    df_decomp = load_existing_summary(decomp_dir, "decompression")

    min_dir = output_dir / "min_energy"
    min_dir.mkdir(parents=True, exist_ok=True)

    if df_comp.empty and df_decomp.empty:
        print("  Warning: No compression or decompression summary files found.")
        return

    # Map all evaluated pressures
    p_comp = set(df_comp["Pressure_GPa"]) if not df_comp.empty else set()
    p_decomp = set(df_decomp["Pressure_GPa"]) if not df_decomp.empty else set()
    pressures = sorted(list(p_comp.union(p_decomp)))

    min_records = []
    for p in pressures:
        row_c = df_comp[np.isclose(df_comp["Pressure_GPa"], p)] if not df_comp.empty else pd.DataFrame()
        row_d = df_decomp[np.isclose(df_decomp["Pressure_GPa"], p)] if not df_decomp.empty else pd.DataFrame()

        c_conv = not row_c.empty and is_row_converged(row_c.iloc[0])
        d_conv = not row_d.empty and is_row_converged(row_d.iloc[0])

        if c_conv and d_conv:
            h_c = float(row_c.iloc[0]["Enthalpy_eV"])
            h_d = float(row_d.iloc[0]["Enthalpy_eV"])
            if h_c <= h_d:
                best_row = row_c.iloc[0].to_dict()
                best_row["Winning_Branch"] = "compression"
                best_row["Delta_H_decomp_minus_comp_eV"] = h_d - h_c
            else:
                best_row = row_d.iloc[0].to_dict()
                best_row["Winning_Branch"] = "decompression"
                best_row["Delta_H_decomp_minus_comp_eV"] = h_d - h_c
        elif c_conv:
            best_row = row_c.iloc[0].to_dict()
            best_row["Winning_Branch"] = "compression"
            best_row["Delta_H_decomp_minus_comp_eV"] = np.nan
        elif d_conv:
            best_row = row_d.iloc[0].to_dict()
            best_row["Winning_Branch"] = "decompression"
            best_row["Delta_H_decomp_minus_comp_eV"] = np.nan
        else:
            continue

        p_str = f"{abs(p):.1f}GPa"
        branch = best_row["Winning_Branch"]
        src_cif = output_dir / branch / f"optimized_{p_str}.cif"
        src_xyz = output_dir / branch / f"optimized_{p_str}.xyz"

        dst_cif = output_dir / f"optimized_{p_str}.cif"
        dst_xyz = output_dir / f"optimized_{p_str}.xyz"
        min_cif = min_dir / f"optimized_{p_str}.cif"
        min_xyz = min_dir / f"optimized_{p_str}.xyz"

        if src_cif.exists():
            shutil.copy2(src_cif, dst_cif)
            shutil.copy2(src_cif, min_cif)
        if src_xyz.exists():
            shutil.copy2(src_xyz, dst_xyz)
            shutil.copy2(src_xyz, min_xyz)

        # Copy corresponding minimization logs and trajectories
        for label in ["fire", "rfo"]:
            src_log = output_dir / branch / f"optimization_{label}_{p_str}.log"
            dst_log = output_dir / f"optimization_{label}_{p_str}.log"
            min_log = min_dir / f"optimization_{label}_{p_str}.log"
            if src_log.exists():
                shutil.copy2(src_log, dst_log)
                shutil.copy2(src_log, min_log)

            src_traj = output_dir / branch / f"optimization_{label}_{p_str}.traj"
            dst_traj = output_dir / f"optimization_{label}_{p_str}.traj"
            min_traj = min_dir / f"optimization_{label}_{p_str}.traj"
            if src_traj.exists():
                shutil.copy2(src_traj, dst_traj)
                shutil.copy2(src_traj, min_traj)

        min_records.append(best_row)
        print(f"  {p_str:>8s}: Selected {branch:<13s} (H = {best_row['Enthalpy_per_atom_eV']:.6f} eV/at, V = {best_row['Volume_ang3']:.2f} Å³)")

    df_min = pd.DataFrame(min_records)

    # Save min energy summary CSV and TSV
    min_csv = min_dir / "RHO_min_energy_summary.csv"
    min_tsv = min_dir / "RHO_min_energy_summary.tsv"
    df_min.to_csv(min_csv, index=False)
    df_min.to_csv(min_tsv, sep="\t", index=False)
    print(f"\n  Saved min-energy envelope: {min_csv}")

    # Synchronize top-level RHO_optimization_summary.csv / .tsv
    top_csv = WORKDIR / "RHO_optimization_summary.csv"
    top_tsv = WORKDIR / "RHO_optimization_summary.tsv"
    df_min.to_csv(top_csv, index=False)
    df_min.to_csv(top_tsv, sep="\t", index=False)
    print(f"  Updated master compatibility summary: {top_csv}")


def main():
    parser = argparse.ArgumentParser(description="RHO Multi-Pressure Optimization (Compression & Decompression)")
    parser.add_argument("--structure", type=str, default=None, help="Path to initial structure (default: auto-discover RHO_IZA.cif)")
    parser.add_argument("--model-path", type=str, default=None, help="Path to model file")
    parser.add_argument("--model-type", type=str, default="auto", choices=["auto", "mace", "deepmd"],
                        help="Calculator type: auto (detect from extension), mace, or deepmd")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (cuda or cpu)")
    parser.add_argument("--direction", type=str, default="both", choices=["both", "compression", "decompression"],
                        help="Direction of pressure sweep: both (compression then decompression), compression, or decompression")
    parser.add_argument("--fmax-fire", type=float, default=0.001, help="fmax for Stage 1 FIRE pre-optimization (eV/Å, default: 0.001)")
    parser.add_argument("--fmax-rfo", type=float, default=0.0001, help="fmax for Stage 2 RFO refinement (eV/Å, default: 0.0001)")
    parser.add_argument("--maxsteps-fire", type=int, default=5000, help="Maximum steps for Stage 1 FIRE")
    parser.add_argument("--maxsteps-rfo", type=int, default=5000, help="Maximum steps for Stage 2 RFO")
    parser.add_argument("--maxstep", type=float, default=0.04, help="Maximum atomic step displacement limiter (Å)")
    parser.add_argument("--rattle-std", type=float, default=0.0, help="Standard deviation for initial rattling (default: 0.0 = no rattling)")
    parser.add_argument("--rattle-seed", type=int, default=0, help="Random seed for rattling")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_path)
    structure_file = resolve_structure_path(args.structure)

    # Determine model type
    model_type = args.model_type
    if model_type == "auto":
        if str(model_path).endswith(".pb"):
            model_type = "deepmd"
        else:
            model_type = "mace"

    model_name = "MACE-SiO2"
    if model_type == "deepmd":
        model_name = "DeepMD"
    elif "mace_agnesi" in str(model_path).lower() or "m0" in str(WORKDIR).lower():
        model_name = "MACE-m0"

    print("=" * 80)
    print(f"RHO Multi-Pressure Optimization: FIRE + RFO ({model_name})")
    print("=" * 80)
    print(f"Structure File:  {structure_file}")
    print(f"Model Path:      {model_path}")
    print(f"Model Type:      {model_type}")
    print(f"Device:          {args.device}")
    print(f"Working Dir:     {WORKDIR}")
    print(f"Direction:       {args.direction}")
    print(f"FIRE fmax:       {args.fmax_fire} eV/Å")
    print(f"FIRE maxsteps:   {args.maxsteps_fire}")
    print(f"RFO fmax:        {args.fmax_rfo} eV/Å")
    print(f"RFO maxsteps:    {args.maxsteps_rfo}")
    print(f"Maxstep limiter: {args.maxstep} Å")
    if args.rattle_std > 0:
        print(f"Rattle:          stdev={args.rattle_std} Å (Seed: {args.rattle_seed})")
    else:
        print("Rattle:          None (pristine unperturbed starting structure)")
    print("=" * 80)

    # Initialize Calculator
    if model_type == "deepmd":
        if DP is None:
            raise ImportError("deepmd is not installed. Please activate deepmd_env or mace_env with deepmd.")
        calc = DP(model=str(model_path))
    else:
        if MACECalculator is None:
            raise ImportError("mace is not installed. Please activate mace_env.")
        kwargs = {
            "model_paths": str(model_path),
            "device": args.device,
            "default_dtype": "float64",
            "enable_cueq": True,
        }
        if model_name == "MACE-SiO2":
            kwargs["head"] = "target_head"

        try:
            calc = MACECalculator(**kwargs)
        except Exception as e:
            print(f"  Warning: MACECalculator with enable_cueq=True failed ({e}). Falling back to enable_cueq=False...")
            kwargs["enable_cueq"] = False
            calc = MACECalculator(**kwargs)

    out_base = WORKDIR / "outputs_optimization"
    out_base.mkdir(parents=True, exist_ok=True)
    comp_dir = out_base / "compression"
    decomp_dir = out_base / "decompression"

    initial_atoms = read(str(structure_file))
    if args.rattle_std > 0:
        print(f"Applying one-time rattling (stdev={args.rattle_std} Å, seed={args.rattle_seed}) to initial structure...")
        initial_atoms.rattle(stdev=args.rattle_std, seed=args.rattle_seed)

    pressures_comp = DEFAULT_PRESSURES_COMPRESSION
    pressures_decomp = DEFAULT_PRESSURES_DECOMPRESSION

    # --- Compression Branch ---
    if args.direction in ["both", "compression"]:
        print("\n" + "#" * 80)
        print("Starting Sequential Hydrostatic Compression Sweep (0.0 -> 2.0 GPa)")
        print("#" * 80)
        comp_records, last_comp_atoms = run_pressure_branch(
            direction="compression",
            pressures=pressures_comp,
            initial_atoms=initial_atoms,
            calc=calc,
            out_dir=comp_dir,
            model_name=model_name,
            fmax_fire=args.fmax_fire,
            fmax_rfo=args.fmax_rfo,
            maxsteps_fire=args.maxsteps_fire,
            maxsteps_rfo=args.maxsteps_rfo,
            maxstep_dr=args.maxstep
        )
        print(f"\nCompression sweep completed ({len(comp_records)} pressure points evaluated).")
    else:
        last_comp_atoms = None

    # --- Decompression Branch ---
    if args.direction in ["both", "decompression"]:
        print("\n" + "#" * 80)
        print("Starting Sequential Hydrostatic Decompression Sweep (2.0 -> 0.0 GPa)")
        print("#" * 80)

        decomp_seed = None
        if last_comp_atoms is not None:
            decomp_seed = last_comp_atoms.copy()
        else:
            p_max_str = f"{pressures_decomp[0]:.1f}GPa"
            cand_cif = comp_dir / f"optimized_{p_max_str}.cif"
            cand_xyz = comp_dir / f"optimized_{p_max_str}.xyz"
            if cand_cif.exists():
                decomp_seed = read(str(cand_cif))
            elif cand_xyz.exists():
                decomp_seed = read(str(cand_xyz))
            else:
                print(f"Warning: No converged compression state found at {p_max_str}. Falling back to initial structure.")
                decomp_seed = initial_atoms.copy()

        decomp_records, _ = run_pressure_branch(
            direction="decompression",
            pressures=pressures_decomp,
            initial_atoms=decomp_seed,
            calc=calc,
            out_dir=decomp_dir,
            model_name=model_name,
            fmax_fire=args.fmax_fire,
            fmax_rfo=args.fmax_rfo,
            maxsteps_fire=args.maxsteps_fire,
            maxsteps_rfo=args.maxsteps_rfo,
            maxstep_dr=args.maxstep
        )
        print(f"\nDecompression sweep completed ({len(decomp_records)} pressure points evaluated).")

    # --- Ground-State Minimum-Energy Envelope ---
    if args.direction == "both" or (comp_dir.exists() and decomp_dir.exists()):
        extract_min_energy_envelope(
            comp_dir=comp_dir,
            decomp_dir=decomp_dir,
            output_dir=out_base,
            model_name=model_name
        )

    print("\n" + "=" * 80)
    print("RHO Multi-Pressure Optimization Complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()