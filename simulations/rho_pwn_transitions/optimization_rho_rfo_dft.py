#!/usr/bin/env python3
"""
Test 05: RHO Multi-Pressure Optimization with Single-Stage RFO (DFT-Matched fmax).
Performs sequential compression (0.0 -> 2.0 GPa) and decompression (2.0 -> 0.0 GPa).

Protocol:
  1. Starting structure: RHO_IZA.cif (Im-3m, 144 atoms: 48 Si, 96 O).
  2. No atomic rattling applied to starting structure (pristine unperturbed geometry).
  3. Sequential structure propagation using the previous successfully converged pressure point.
  4. Single-stage optimization with FrechetCellFilter using RFO ONLY (no Stage 1 FIRE pre-relaxation).
  5. Convergence stopping criterion: target fmax dynamically matched to reference DFT (r2SCAN+rVV10)
     structures from Calculations/Analysis/data/simulated/T05_RHO_residual_stress_convergence.tsv
     (mean ~ 0.00274 eV/Å, range 0.00178 to 0.00432 eV/Å across 0.0 to 2.0 GPa).
  6. Trajectories (.traj), logs (.log), CIFs, and extxyz saved per pressure state.
  7. Robust restartability: reads existing .csv or .tsv summaries, skipping already converged calculations.
  8. Ground-state minimum-energy envelope extraction comparing compression vs decompression.
  9. Isolated output directory (outputs_rfo_dft/) to strictly prevent overwriting existing FIRE+RFO results.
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

# Reference DFT (r2SCAN+rVV10) max atomic force table from T05_RHO_residual_stress_convergence.tsv
# Embedded as fail-safe fallback when TSV file is not directly accessible on remote cluster nodes
DFT_FMAX_TABLE = {
    0.0: 0.003076543515050616,
    0.1: 0.0024556241569100106,
    0.2: 0.0028158227927197405,
    0.3: 0.002955939952028796,
    0.4: 0.002605976592373769,
    0.5: 0.0026495614731498495,
    0.6: 0.003232532907798465,
    0.7: 0.00205345586755596,
    0.8: 0.0022773833669367132,
    0.9: 0.0037881292216607396,
    1.0: 0.002203044484344336,
    1.1: 0.0020132672450521812,
    1.2: 0.004316136350950929,
    1.3: 0.0017795552815240104,
    1.4: 0.0025428782904417585,
    1.5: 0.003068528474692715,
    1.6: 0.0022868815010839544,
    1.7: 0.0021903967677112746,
    1.8: 0.002660701599202737,
    1.9: 0.003924294076646143,
    2.0: 0.002695273826534143,
}
DFT_MEAN_FMAX = 0.002742


def load_dft_fmax_targets(custom_path=None):
    """
    Loads pressure-dependent target fmax dictionary from T05_RHO_residual_stress_convergence.tsv.
    Falls back to embedded DFT_FMAX_TABLE if file not found.
    """
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))
    candidates.extend([
        REPO_ROOT / "Calculations" / "Analysis" / "data" / "simulated" / "T05_RHO_residual_stress_convergence.tsv",
        WORKDIR / "T05_RHO_residual_stress_convergence.tsv",
        Path("T05_RHO_residual_stress_convergence.tsv"),
        WORKDIR.parents[1] / "Analysis" / "data" / "simulated" / "T05_RHO_residual_stress_convergence.tsv",
    ])
    for c in candidates:
        if c and c.exists() and c.stat().st_size > 0:
            try:
                df = pd.read_csv(c, sep="\t")
                dft_df = df[df["Model"].astype(str).str.startswith("DFT")]
                if not dft_df.empty and "Max_Atomic_Force_eV_A" in dft_df.columns:
                    targets = {}
                    for _, row in dft_df.iterrows():
                        p = round(float(row["Pressure_GPa"]), 2)
                        f = float(row["Max_Atomic_Force_eV_A"])
                        targets[p] = f
                    print(f"Loaded {len(targets)} DFT fmax targets from: {c.resolve()}")
                    return targets
            except Exception as e:
                print(f"Warning: Failed reading {c} ({e}), falling back to embedded DFT table.")
    print("Notice: Using embedded DFT fmax targets table (T05_RHO_residual_stress_convergence.tsv).")
    return dict(DFT_FMAX_TABLE)


def get_target_fmax_for_pressure(pressure_gpa, fmax_mode="per-pressure", fmax_constant=DFT_MEAN_FMAX, targets_dict=None):
    """Resolves target fmax for the specified pressure point based on mode."""
    if fmax_mode == "constant":
        return float(fmax_constant)

    p_key = round(float(pressure_gpa), 2)
    table = targets_dict if targets_dict else DFT_FMAX_TABLE
    for p_ref, f_ref in table.items():
        if np.isclose(p_ref, p_key, atol=1e-3):
            return float(f_ref)

    # Fallback to constant if pressure not explicitly in reference table
    return float(fmax_constant)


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


def compute_metrics(atoms, pressure_gpa, direction, model_name, target_fmax, nsteps_rfo, is_converged):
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
    max_stress_dev_bar = max_stress_dev_GPa * 10000.0

    # Hydrostatic pressure error: Delta P = P_calc - P_target
    p_calc_gpa = -float(np.mean(stress_GPa[:3]))
    delta_p_gpa = p_calc_gpa - float(pressure_gpa)
    delta_p_bar = delta_p_gpa * 10000.0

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
        "Target_DFT_fmax_eV_per_ang": float(target_fmax),
        "Max_Stress_Deviation_GPa": max_stress_dev_GPa,
        "Max_Stress_Deviation_bar": max_stress_dev_bar,
        "Delta_P_hydrostatic_GPa": delta_p_gpa,
        "Delta_P_hydrostatic_bar": delta_p_bar,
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
        "Number_of_RFO_steps": int(nsteps_rfo),
        "Final_Convergence_Status": conv_status,
        "Status": conv_status,
    }
    return rec


def optimize_single_state(atoms, calc, pressure_gpa, direction,
                          target_fmax, maxsteps_rfo, maxstep_dr,
                          out_dir, model_name="MACE-SiO2"):
    """
    Executes single-stage RFO minimization using FrechetCellFilter
    with fmax convergence threshold matched to reference DFT.
    Saves trajectories and logs.
    """
    p_str = f"{abs(pressure_gpa):.1f}GPa"
    cif_out = out_dir / f"optimized_{p_str}.cif"
    xyz_out = out_dir / f"optimized_{p_str}.xyz"
    log_rfo = out_dir / f"optimization_rfo_{p_str}.log"
    traj_rfo = out_dir / f"optimization_rfo_{p_str}.traj"

    atoms.calc = calc
    scalar_p = float(pressure_gpa) * units.GPa

    t0 = time.time()
    print(f"\n[{direction.upper()}] Starting RFO optimization at P = {pressure_gpa:.1f} GPa ({p_str})...")
    print(f"  Optimizer:       RFO (Single-Stage, No FIRE)")
    print(f"  Target fmax:     {target_fmax:.6f} eV/Å (DFT-matched)")
    print(f"  Max steps:       {maxsteps_rfo}")
    print(f"  Max step size:   {maxstep_dr} Å")
    print(f"  Logfile:         {log_rfo.name} | Trajectory: {traj_rfo.name}")

    cell_filter = FrechetCellFilter(atoms, scalar_pressure=scalar_p)
    opt = RFO(cell_filter, maxstep=maxstep_dr, logfile=str(log_rfo), trajectory=str(traj_rfo))
    opt.run(fmax=target_fmax, steps=maxsteps_rfo)

    is_converged = bool(opt.converged())
    nsteps_rfo = opt.nsteps
    t_elapsed = time.time() - t0

    atoms.calc = calc
    rec = compute_metrics(
        atoms=atoms,
        pressure_gpa=pressure_gpa,
        direction=direction,
        model_name=model_name,
        target_fmax=target_fmax,
        nsteps_rfo=nsteps_rfo,
        is_converged=is_converged
    )
    rec["Optimization_Time_s"] = t_elapsed

    if is_converged:
        write(str(cif_out), atoms)
        write(str(xyz_out), atoms, format="extxyz")
        print(f"  Convergence achieved in {nsteps_rfo} RFO steps ({t_elapsed:.1f}s)!")
        print(f"  Final fmax = {rec['Max_Atomic_Force_eV_per_ang']:.6f} eV/Å <= target {target_fmax:.6f} eV/Å")
        print(f"  Saved: {cif_out.name} and {xyz_out.name}")
        print(f"  Volume = {rec['Volume_ang3']:.2f} Å³, a = {rec['a_ang']:.3f} Å, Space Group = {rec['Space_Group']}")
        return rec, atoms.copy()
    else:
        print(f"  ERROR: Optimization failed to reach target fmax ({target_fmax:.6f} eV/Å) after {nsteps_rfo} RFO steps at P = {pressure_gpa:.1f} GPa!")
        print(f"  Final fmax = {rec['Max_Atomic_Force_eV_per_ang']:.6f} eV/Å")
        return rec, None


def run_pressure_branch(direction, pressures, initial_atoms, calc, out_dir, model_name,
                       fmax_mode, fmax_constant, dft_targets, maxsteps_rfo, maxstep_dr):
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

        target_fmax = get_target_fmax_for_pressure(
            pressure_gpa=p,
            fmax_mode=fmax_mode,
            fmax_constant=fmax_constant,
            targets_dict=dft_targets
        )

        rec, opt_atoms = optimize_single_state(
            atoms=current_atoms,
            calc=calc,
            pressure_gpa=p,
            direction=direction,
            target_fmax=target_fmax,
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
    Copies winning structures and RFO logs.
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

        # Copy RFO minimization logs and trajectories
        src_log = output_dir / branch / f"optimization_rfo_{p_str}.log"
        dst_log = output_dir / f"optimization_rfo_{p_str}.log"
        min_log = min_dir / f"optimization_rfo_{p_str}.log"
        if src_log.exists():
            shutil.copy2(src_log, dst_log)
            shutil.copy2(src_log, min_log)

        src_traj = output_dir / branch / f"optimization_rfo_{p_str}.traj"
        dst_traj = output_dir / f"optimization_rfo_{p_str}.traj"
        min_traj = min_dir / f"optimization_rfo_{p_str}.traj"
        if src_traj.exists():
            shutil.copy2(src_traj, dst_traj)
            shutil.copy2(src_traj, min_traj)

        min_records.append(best_row)
        print(f"  {p_str:>8s}: Selected {branch:<13s} (H = {best_row['Enthalpy_per_atom_eV']:.6f} eV/at, V = {best_row['Volume_ang3']:.2f} Å³, fmax = {best_row['Max_Atomic_Force_eV_per_ang']:.6f} eV/Å)")

    df_min = pd.DataFrame(min_records)

    min_csv = min_dir / "RHO_rfo_dft_min_energy_summary.csv"
    min_tsv = min_dir / "RHO_rfo_dft_min_energy_summary.tsv"
    df_min.to_csv(min_csv, index=False)
    df_min.to_csv(min_tsv, sep="\t", index=False)
    print(f"\n  Saved min-energy envelope: {min_csv}")

    top_csv = WORKDIR / "RHO_rfo_dft_optimization_summary.csv"
    top_tsv = WORKDIR / "RHO_rfo_dft_optimization_summary.tsv"
    df_min.to_csv(top_csv, index=False)
    df_min.to_csv(top_tsv, sep="\t", index=False)
    print(f"  Updated master RFO DFT summary: {top_csv}")


def main():
    parser = argparse.ArgumentParser(description="RHO Multi-Pressure Optimization: Single-Stage RFO with DFT-Matched fmax")
    parser.add_argument("--structure", type=str, default=None, help="Path to initial structure (default: auto-discover RHO_IZA.cif)")
    parser.add_argument("--model-path", type=str, default=None, help="Path to model file")
    parser.add_argument("--model-type", type=str, default="auto", choices=["auto", "mace", "deepmd"],
                        help="Calculator type: auto (detect from extension), mace, or deepmd")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (cuda or cpu)")
    parser.add_argument("--direction", type=str, default="both", choices=["both", "compression", "decompression"],
                        help="Direction of pressure sweep: both (compression then decompression), compression, or decompression")
    parser.add_argument("--fmax-mode", type=str, default="per-pressure", choices=["per-pressure", "constant"],
                        help="Force threshold mode: per-pressure (match exact DFT fmax per P) or constant (default: per-pressure)")
    parser.add_argument("--fmax-rfo", type=float, default=DFT_MEAN_FMAX,
                        help=f"Fallback/constant fmax for RFO (eV/Å, default: {DFT_MEAN_FMAX:.6f})")
    parser.add_argument("--convergence-table", type=str, default=None,
                        help="Path to T05_RHO_residual_stress_convergence.tsv (default: auto-discover)")
    parser.add_argument("--maxsteps-rfo", type=int, default=5000, help="Maximum steps for RFO minimization")
    parser.add_argument("--maxstep", type=float, default=0.04, help="Maximum atomic step displacement limiter (Å)")
    parser.add_argument("--rattle-std", type=float, default=0.0, help="Standard deviation for initial rattling (default: 0.0 = no rattling)")
    parser.add_argument("--rattle-seed", type=int, default=0, help="Random seed for rattling")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory base (default: WORKDIR / outputs_rfo_dft)")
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

    dft_targets = load_dft_fmax_targets(args.convergence_table)

    print("=" * 80)
    print(f"RHO Multi-Pressure Optimization: Single-Stage RFO (DFT-Matched fmax) [{model_name}]")
    print("=" * 80)
    print(f"Structure File:    {structure_file}")
    print(f"Model Path:        {model_path}")
    print(f"Model Type:        {model_type}")
    print(f"Device:            {args.device}")
    print(f"Working Dir:       {WORKDIR}")
    print(f"Direction:         {args.direction}")
    print(f"fmax Mode:         {args.fmax_mode}")
    if args.fmax_mode == "constant":
        print(f"Constant fmax:     {args.fmax_rfo:.6f} eV/Å")
    else:
        print(f"Per-Pressure fmax: Matched to DFT (mean ~ {DFT_MEAN_FMAX:.6f} eV/Å)")
    print(f"RFO maxsteps:      {args.maxsteps_rfo}")
    print(f"Maxstep limiter:   {args.maxstep} Å")
    if args.rattle_std > 0:
        print(f"Rattle:            stdev={args.rattle_std} Å (Seed: {args.rattle_seed})")
    else:
        print("Rattle:            None (pristine unperturbed starting structure)")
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
            "head": "target_head",
        }
        try:
            calc = MACECalculator(**kwargs)
        except Exception as e:
            print(f"  Warning: MACECalculator with enable_cueq=True failed ({e}). Falling back to enable_cueq=False...")
            kwargs["enable_cueq"] = False
            calc = MACECalculator(**kwargs)

    out_base = Path(args.output_dir) if args.output_dir else (WORKDIR / "outputs_rfo_dft")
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
            fmax_mode=args.fmax_mode,
            fmax_constant=args.fmax_rfo,
            dft_targets=dft_targets,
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
            fmax_mode=args.fmax_mode,
            fmax_constant=args.fmax_rfo,
            dft_targets=dft_targets,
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
    print("RHO Single-Stage RFO Optimization Complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
