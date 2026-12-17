#!/usr/bin/env python3
"""
Isothermal-Isobaric (IsotropicMTKNPT) MD Simulation for FAU Zeolite (IZA Structure).
Model: MACE-SiO2 (fine-tuned)
Temperatures: 105K, 200K, 300K, 400K, 475K
Protocol:
  - IsotropicMTKNPT with dt = 1.0 fs, tdamp = 100 fs, pdamp = 1000 fs, P = 0.0 bar
  - 50 ps Equilibration (50,000 steps)
  - 200 ps Production (200,000 steps)
"""

import sys
import os
import argparse
from pathlib import Path
import numpy as np
import ase.io
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.units import fs, bar

def main():
    parser = argparse.ArgumentParser(description="Run IsotropicMTKNPT simulations for FAU.")
    parser.add_argument("--temperatures", nargs="+", type=float, default=[105.0, 200.0, 300.0, 400.0, 475.0],
                        help="Target temperatures in Kelvin.")
    parser.add_argument("--model-path", type=str, default=None, help="Path to MACE model file.")
    parser.add_argument("--structure", type=str, default=None, help="Path to initial FAU.cif structure.")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device: cuda or cpu.")
    parser.add_argument("--dry-run", action="store_true", help="Perform 1-step dry run test without full MD.")
    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent
    REPO_ROOT = SCRIPT_DIR.parents[3]

    # Resolve initial structure
    if args.structure:
        struct_path = Path(args.structure)
    else:
        struct_path = SCRIPT_DIR / "FAU.cif"
        if not struct_path.exists():
            struct_path = REPO_ROOT / "Structures" / "FAU.cif"

    if not struct_path.exists():
        raise FileNotFoundError(f"FAU structure not found at {struct_path}")

    # Resolve model path
    if args.model_path:
        model_path = Path(args.model_path)
    else:
        # Check HPC relative paths or repository paths
        candidates = [
            REPO_ROOT / "Models" / "zeolite.model",
            SCRIPT_DIR.parents[3] / "Models" / "zeolite.model",
            Path("Models/zeolite.model"),
            Path("../../../../Models/zeolite.model")
        ]
        model_path = None
        for c in candidates:
            if c.exists():
                model_path = c.resolve()
                break
        if model_path is None:
            model_path = Path("zeolite.model")

    print("=" * 75)
    print("FAU IsotropicMTKNPT MD SIMULATION — MODEL: MACE-SiO2")
    print(f"Structure:    {struct_path}")
    print(f"Model Path:   {model_path}")
    print(f"Device:       {args.device}")
    print(f"Temperatures: {args.temperatures} K")
    print("=" * 75)

    # Output directory
    output_dir = SCRIPT_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize calculator
    if not args.dry_run:
        from mace.calculators import MACECalculator
        calc = MACECalculator(
            model_paths=str(model_path),
            device=args.device,
            default_dtype="float64",
            enable_cueq=True,
            head="target_head"
        )
    else:
        from ase.calculators.lj import LennardJones
        calc = LennardJones(elements=['Si', 'O'])

    # MD Parameters
    dt = 1.0 * fs
    tau_T = 100.0 * fs
    tau_P = 1000.0 * fs
    P_target = 0.0 * bar

    n_equil = 50000 if not args.dry_run else 10   # 50 ps
    n_prod  = 200000 if not args.dry_run else 10  # 200 ps
    log_interval = 1000 if not args.dry_run else 1 # 1 ps logging

    # Summary tracking
    results = []

    for T in args.temperatures:
        T_str = f"{T:.0f}K"
        print(f"\n>>> Starting Temperature: {T_str} ({T} K) <<<")
        
        # Fresh read from initial structure
        atoms = read(str(struct_path))
        atoms.set_pbc([True, True, True])
        atoms.wrap()
        atoms.calc = calc

        # Maxwell-Boltzmann thermalization
        MaxwellBoltzmannDistribution(atoms, temperature_K=T)
        Stationary(atoms)

        # 1. Equilibration (50 ps)
        print(f"  Stage 1: 50 ps Equilibration ({n_equil} steps)...")
        dyn_eq = IsotropicMTKNPT(
            atoms,
            timestep=dt,
            temperature_K=T,
            pressure_au=P_target,
            tdamp=tau_T,
            pdamp=tau_P,
            logfile=str(output_dir / f"equil_{T_str}.log"),
            trajectory=str(output_dir / f"equil_{T_str}.traj"),
            loginterval=log_interval
        )
        dyn_eq.run(n_equil)
        atoms.wrap()
        write(str(output_dir / f"equilibrated_{T_str}.cif"), atoms)

        # 2. Production (200 ps)
        print(f"  Stage 2: 200 ps Production ({n_prod} steps)...")
        dyn_prod = IsotropicMTKNPT(
            atoms,
            timestep=dt,
            temperature_K=T,
            pressure_au=P_target,
            tdamp=tau_T,
            pdamp=tau_P,
            logfile=str(output_dir / f"prod_{T_str}.log"),
            trajectory=str(output_dir / f"prod_{T_str}.traj"),
            loginterval=log_interval
        )
        dyn_prod.run(n_prod)
        atoms.wrap()
        write(str(output_dir / f"final_{T_str}.cif"), atoms)
        
        # Read production trajectory and compute averages
        traj = Trajectory(str(output_dir / f"prod_{T_str}.traj"))
        volumes = [f.get_volume() for f in traj]
        cell_as = [f.cell.cellpar()[0] for f in traj]
        mean_v = float(np.mean(volumes))
        std_v = float(np.std(volumes))
        mean_a = float(np.mean(cell_as))
        std_a = float(np.std(cell_as))
        
        print(f"  Done {T_str}: <V> = {mean_v:.2f} ± {std_v:.2f} Å³, <a> = {mean_a:.4f} ± {std_a:.4f} Å")
        results.append({
            "Temperature_K": T,
            "Mean_Volume_ang3": mean_v,
            "Std_Volume_ang3": std_v,
            "Mean_a_ang": mean_a,
            "Std_a_ang": std_a
        })

    # Save summary TSV
    import pandas as pd
    df_res = pd.DataFrame(results)
    tsv_out = output_dir / "fau_isotropic_npt_summary.tsv"
    df_res.to_csv(tsv_out, sep="\t", index=False)
    print("\n" + "=" * 75)
    print(f"ALL TEMPERATURES COMPLETED! Summary saved to {tsv_out}")
    print("=" * 75)

if __name__ == "__main__":
    main()
