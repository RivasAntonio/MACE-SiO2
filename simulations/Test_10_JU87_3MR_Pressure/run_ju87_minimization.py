#!/usr/bin/env python3
"""
Test 10: JU-87 (3MR) Out-of-Distribution Pressure Benchmark Minimization Runner

Performs two-stage BFGS (1e-3 eV/A) -> RFO (1e-4 eV/A) geometry optimization with FrechetCellFilter
for the JU-87 supercell (204 atoms: 68 Si, 136 O; containing 12 3-membered rings) across 5 hydrostatic pressures:
  - negat_00.40GPa (-0.40 GPa)
  - negat_00.20GPa (-0.20 GPa)
  - posit_00.00GPa ( 0.00 GPa)
  - posit_01.00GPa (+1.00 GPa)
  - posit_01.50GPa (+1.50 GPa)

Models supported:
  - MACE-SiO2 (Fine-tuned zeolite foundation model)
  - MACE-m0 (Agnesi medium foundation model)
  - DeepMD (DeePMD-kit zeolite potential)

Cluster paths (pre-configured):
  /mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/{zeo_model.pb,mace_agnesi_medium.model,zeolite.model}
"""

import sys
import os
import argparse
import time
from pathlib import Path
import pandas as pd
import numpy as np
from ase import units
from ase.io import read, write, Trajectory
from ase.optimize import BFGS, RFO
from ase.filters import FrechetCellFilter
import spglib

# Add ~/bin to sys.path for ring_distorsion.py
HOME = Path.home()
BIN_DIR = HOME / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

try:
    import ring_distorsion as rd
except ImportError:
    rd = None

# Paths
TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parents[2]
INPUT_STRUCTURE = TEST_DIR / "JU-87_supercell_112_POSCAR.vasp"
if not INPUT_STRUCTURE.exists():
    INPUT_STRUCTURE = TEST_DIR / "dft" / "JU-87_supercell_112_POSCAR.vasp"

# Target pressures
PRESSURES = [
    ("negat_00.40GPa", -0.40),
    ("negat_00.20GPa", -0.20),
    ("posit_00.00GPa",  0.00),
    ("posit_01.00GPa",  1.00),
    ("posit_01.50GPa",  1.50),
]

# Model definitions with cluster and local paths
MODEL_CONFIGS = {
    "DeepMD": {
        "out_dir_name": "DeepMD",
        "cluster_model": "/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeo_model.pb",
        "local_model": REPO_ROOT / "Models" / "zeo_model.pb",
        "calc_type": "deepmd",
    },
    "MACE-m0": {
        "out_dir_name": "MACE-m0",
        "cluster_model": "/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/mace_agnesi_medium.model",
        "local_model": REPO_ROOT / "Models" / "mace_agnesi_medium.model",
        "calc_type": "mace_m0",
    },
    "MACE-SiO2": {
        "out_dir_name": "MACE-SiO2",
        "cluster_model": "/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model",
        "local_model": REPO_ROOT / "Models" / "zeolite.model",
        "calc_type": "mace_ft",
    },
}


def resolve_model_path(model_key, custom_path=None):
    """Resolve model file path checking custom, cluster, and local repo paths."""
    if custom_path:
        p = Path(custom_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified custom model path not found: {custom_path}")

    cfg = MODEL_CONFIGS[model_key]
    cluster_p = Path(cfg["cluster_model"])
    if cluster_p.exists():
        return cluster_p

    local_p = Path(cfg["local_model"])
    if local_p.exists():
        return local_p

    # Default to cluster path as primary target
    return cluster_p


def init_calculator(model_key, model_path=None, device="cuda"):
    """Initialize ASE calculator for the requested model."""
    cfg = MODEL_CONFIGS[model_key]
    resolved_path = resolve_model_path(model_key, model_path)

    print("=" * 80)
    print(f"Initializing [{model_key}] calculator")
    print(f"Device:     {device}")
    print(f"Model file: {resolved_path}")
    print("=" * 80)

    if cfg["calc_type"] == "mace_ft":
        from mace.calculators import MACECalculator
        return MACECalculator(
            model_paths=str(resolved_path),
            device=device,
            default_dtype="float64",
            enable_cueq=True,
            head="target_head",
        )
    elif cfg["calc_type"] == "mace_m0":
        from mace.calculators import MACECalculator
        return MACECalculator(
            model_paths=str(resolved_path),
            device=device,
            default_dtype="float64",
            enable_cueq=True,
        )
    elif cfg["calc_type"] == "deepmd":
        from deepmd.calculator import DP
        return DP(model=str(resolved_path))
    else:
        raise ValueError(f"Unknown calculator type: {cfg['calc_type']}")


def analyze_rings_3mr(structure_path):
    """Analyze 3MR ring count and distortion delta via ~/bin/ring_distorsion.py."""
    if rd is None:
        return 0, None
    try:
        res = rd.analyse_structure(str(structure_path), lengths=[3], verbose=False)
        if 3 in res:
            return res[3].get("n_rings", 0), res[3].get("Delta", None)
    except Exception as e:
        print(f"Ring analysis warning on {structure_path}: {e}")
    return 0, None


def get_space_group(atoms, symprec=1e-2):
    """Determine space group symbol and number."""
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


def run_optimization(
    model_key,
    pressures=None,
    model_path=None,
    device="cuda",
    max_steps=15000,
    skip_existing=True,
    fmax_bfgs=1e-3,
    fmax_rfo=1e-4,
):
    """Execute full 5-pressure minimization suite for a specific model."""
    if pressures is None:
        pressures = PRESSURES

    cfg = MODEL_CONFIGS[model_key]
    model_dir = TEST_DIR / cfg["out_dir_name"]
    outputs_dir = model_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    calc = init_calculator(model_key, model_path=model_path, device=device)

    summary_records = []
    print(f"\n>>> Starting JU-87 optimization suite for [{model_key}] across {len(pressures)} pressure(s)...")

    for p_label, p_val_gpa in pressures:
        p_dir = outputs_dir / p_label
        p_dir.mkdir(parents=True, exist_ok=True)

        opt_cif = p_dir / "optimized.cif"
        opt_xyz = p_dir / "optimized.xyz"
        traj_file = p_dir / "minimization.traj"
        log_bfgs = p_dir / "opt_bfgs.log"
        log_rfo = p_dir / "opt_rfo.log"

        print("-" * 80)
        print(f"[{model_key}] Target Pressure: {p_label} ({p_val_gpa:+.2f} GPa)")
        print("-" * 80)

        # Check if already completed
        if skip_existing and opt_cif.exists() and opt_cif.stat().st_size > 0:
            print(f"  Existing converged structure found at {opt_cif}. Reading metrics...")
            try:
                atoms_done = read(str(opt_cif))
                atoms_done.calc = calc
                e_tot = atoms_done.get_potential_energy()
                vol = atoms_done.get_volume()
                n_at = len(atoms_done)
                a, b, c, alpha, beta, gamma = atoms_done.cell.cellpar()
                fd_si = (68.0 / vol) * 1000.0
                sg_str, sg_num = get_space_group(atoms_done)
                n_3mr, delta_3mr = analyze_rings_3mr(opt_cif)

                summary_records.append({
                    "Model": model_key,
                    "Structure": "JU-87_supercell_112",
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
                    "Rings_3MR_count": n_3mr,
                    "Delta_3MR_ang": delta_3mr,
                    "Status": "Converged (Existing)",
                })
                continue
            except Exception as e:
                print(f"  Failed reading existing output, re-running optimization: {e}")

        # Fresh optimization
        t0 = time.time()
        atoms = read(str(INPUT_STRUCTURE))
        atoms.calc = calc
        atoms.set_constraint(None)

        p_eV_A3 = p_val_gpa * units.GPa
        filtered_atoms = FrechetCellFilter(atoms, scalar_pressure=p_eV_A3)

        # Stage 1: BFGS
        print(f"  Stage 1: BFGS relaxation to fmax = {fmax_bfgs:.1e} eV/A (maxstep = 0.04 A)...")
        opt1 = BFGS(filtered_atoms, logfile=str(log_bfgs), trajectory=str(traj_file), maxstep=0.04)
        conv1 = opt1.run(fmax=fmax_bfgs, steps=max_steps)
        n_steps1 = opt1.get_number_of_steps()
        print(f"  Stage 1 completed in {n_steps1} steps (Converged={conv1}).")

        # Stage 2: RFO
        print(f"  Stage 2: RFO refinement to fmax = {fmax_rfo:.1e} eV/A (maxstep = 0.04 A)...")
        opt2 = RFO(filtered_atoms, logfile=str(log_rfo), trajectory=str(traj_file), maxstep=0.04)
        conv2 = opt2.run(fmax=fmax_rfo, steps=max_steps)
        n_steps2 = opt2.get_number_of_steps()
        print(f"  Stage 2 completed in {n_steps2} steps (Converged={conv2}).")

        elapsed = time.time() - t0

        # Save final relaxed structure
        write(str(opt_cif), atoms)
        write(str(opt_xyz), atoms)

        # Evaluate final properties
        e_tot = atoms.get_potential_energy()
        vol = atoms.get_volume()
        n_at = len(atoms)
        a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
        fd_si = (68.0 / vol) * 1000.0
        sg_str, sg_num = get_space_group(atoms)
        n_3mr, delta_3mr = analyze_rings_3mr(opt_cif)
        status = "Converged" if (conv1 and conv2) else "MaxStepsReached"

        print(f"  Optimization Finished in {elapsed:.1f} s | Status: {status}")
        print(f"  Volume: {vol:.2f} A^3 ({vol/n_at:.3f} A^3/atom) | FD_Si: {fd_si:.2f} T/1000A^3")
        print(f"  Energy: {e_tot:.4f} eV ({e_tot/n_at:.4f} eV/atom)")
        print(f"  3MR Rings: {n_3mr} / 12 (Delta_3 = {delta_3mr if delta_3mr is not None else 0.0:.5f} A)")
        print(f"  Outputs saved to: {p_dir}")

        summary_records.append({
            "Model": model_key,
            "Structure": "JU-87_supercell_112",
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
            "Rings_3MR_count": n_3mr,
            "Delta_3MR_ang": delta_3mr,
            "Steps_BFGS": n_steps1,
            "Steps_RFO": n_steps2,
            "Elapsed_Seconds": elapsed,
            "Status": status,
        })

    df = pd.DataFrame(summary_records)
    summary_tsv = model_dir / f"summary_{model_key}.tsv"
    df.to_csv(summary_tsv, sep="\t", index=False)
    print(f"\n>>> Saved [{model_key}] summary table to:\n  -> {summary_tsv}")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Test 10: JU-87 (3MR) Out-of-Distribution Pressure Benchmark Minimization"
    )
    parser.add_argument(
        "--model",
        choices=["MACE-SiO2", "MACE-m0", "DeepMD", "all"],
        default="all",
        help="Machine learning model to evaluate (default: all)",
    )
    parser.add_argument(
        "--pressure",
        type=float,
        default=None,
        help="Filter for a specific pressure in GPa (e.g. 0.0, -0.4, 1.5). Default: all 5 pressures.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Custom path to model weights file (overrides default cluster/local search).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Compute device for calculator (default: cuda)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15000,
        help="Maximum optimization steps per stage (default: 15000)",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Force re-run optimizations even if converged outputs already exist.",
    )

    args = parser.parse_args()

    # Pressure filtering
    target_pressures = PRESSURES
    if args.pressure is not None:
        target_pressures = [p for p in PRESSURES if abs(p[1] - args.pressure) < 1e-4]
        if not target_pressures:
            print(f"Error: Pressure {args.pressure} GPa is not in target list: {[p[1] for p in PRESSURES]}")
            sys.exit(1)

    models_to_run = (
        ["MACE-SiO2", "MACE-m0", "DeepMD"] if args.model == "all" else [args.model]
    )

    all_dfs = []
    for m in models_to_run:
        df_m = run_optimization(
            model_key=m,
            pressures=target_pressures,
            model_path=args.model_path,
            device=args.device,
            max_steps=args.max_steps,
            skip_existing=(not args.force_rerun),
        )
        all_dfs.append(df_m)

    if len(all_dfs) > 1:
        master_df = pd.concat(all_dfs, ignore_index=True)
        master_tsv = TEST_DIR / "summary_all_models.tsv"
        master_df.to_csv(master_tsv, sep="\t", index=False)
        print(f"\nMaster summary across all models saved to:\n  -> {master_tsv}")


if __name__ == "__main__":
    main()
