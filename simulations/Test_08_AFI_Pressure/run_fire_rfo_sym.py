"""
Two-stage (FIRE -> RFO) geometry optimization of AFI unit cell structure under hydrostatic
compression and decompression using mace_ft potential (Symmetry: FixSymmetry).

Trajectory:
  - Compression:   [0.0, 0.6, 1.2, 1.8, 2.5, 3.2, 4.0, 5.0] GPa
  - Decompression: [5.0, 4.0, 3.2, 2.5, 1.8, 1.2, 0.6, 0.0] GPa

Protocols:
  - Structure: 72-atom IZA unit cell (AFI_IZA.cif)
  - Constraint: FixSymmetry (strictly preserves P6/mcc hexagonal symmetry, a=b, gamma=120°)
  - Filter: FrechetCellFilter with scalar_pressure
  - Stage 1: FIRE optimizer down to fmax = 1e-3 eV/Å (maxstep = 0.04 Å, unconstrained steps)
  - Stage 2: RFO (Rational Function Optimizer) refinement to fmax = 1e-4 eV/Å (maxstep = 0.04 Å, unconstrained steps)
"""

import sys
import time
from pathlib import Path
import pandas as pd
from ase import units
from ase.io import read, write
from ase.optimize import FIRE, RFO
from ase.filters import FrechetCellFilter
from ase.constraints import FixSymmetry
from mace.calculators import MACECalculator

# ============================================================================
# Paths & Model Setup
# ============================================================================
WORKDIR = Path(__file__).resolve().parent
BASE_DIR = WORKDIR.parent.parent.parent

HPC_MODEL = Path("/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/zeolite.model")
LOCAL_MODEL = BASE_DIR / "Models/zeolite.model"
MODEL_PATH = HPC_MODEL if HPC_MODEL.exists() else (LOCAL_MODEL if LOCAL_MODEL.exists() else HPC_MODEL)

STRUCTURE_PATH = WORKDIR / "AFI_IZA.cif"
if not STRUCTURE_PATH.exists():
    STRUCTURE_PATH = BASE_DIR / "Structures" / "AFI_IZA.cif"
if not STRUCTURE_PATH.exists():
    raise FileNotFoundError(f"Structure file {STRUCTURE_PATH} not found.")

OUTPUT_DIR = WORKDIR / "outputs_fire_rfo_sym"
OUTPUT_COMP_DIR = OUTPUT_DIR / "compression"
OUTPUT_DECOMP_DIR = OUTPUT_DIR / "decompression"

OUTPUT_COMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DECOMP_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Pressure Schedules (GPa) - Matched to Experimental Points
# ============================================================================
PRESSURES_COMPRESSION = [0.0, 0.6, 1.2, 1.8, 2.5, 3.2, 4.0, 5.0]
PRESSURES_DECOMPRESSION = [5.0, 4.0, 3.2, 2.5, 1.8, 1.2, 0.6, 0.0]

# ============================================================================
# Calculator Initialization
# ============================================================================
print("=" * 80)
print(f"Loading model from: {MODEL_PATH}")
print("=" * 80)

calc = MACECalculator(
    model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float64",
    enable_cueq=True,
    head='target_head'
)

def run_two_stage_optimization(atoms, pressure_gpa, direction, out_dir):
    """
    Run two-stage FIRE -> RFO optimization under hydrostatic pressure.
    """
    pressure_str = f"{pressure_gpa:.1f}GPa"
    print(f"\n[{direction.upper()}] Optimizing at P = {pressure_str} (FrechetCellFilter + FixSymmetry)")
    
    atoms.calc = calc
    
    # Attach FixSymmetry constraint
    sym_constraint = FixSymmetry(atoms)
    atoms.set_constraint(sym_constraint)
    
    pressure_eV_A3 = pressure_gpa * units.GPa
    filtered_atoms = FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3)
    
    # Stage 1: FIRE
    log_s1 = out_dir / f"opt_fire_{pressure_str}.log"
    print(f"  -> Stage 1: FIRE relaxation (target fmax = 1e-3 eV/Å)...")
    opt1 = FIRE(filtered_atoms, logfile=str(log_s1), maxstep=0.04)
    opt1.run(fmax=1e-3)
    
    # Stage 2: RFO
    log_rfo = out_dir / f"opt_rfo_{pressure_str}.log"
    print(f"  -> Stage 2: RFO refinement (target fmax = 1e-4 eV/Å)...")
    opt2 = RFO(filtered_atoms, logfile=str(log_rfo), maxstep=0.04)
    opt2.run(fmax=1e-4)
    
    # Save optimized outputs
    optimized_xyz = out_dir / f"optimized_{pressure_str}.xyz"
    optimized_cif = out_dir / f"optimized_{pressure_str}.cif"
    write(optimized_xyz, atoms)
    write(optimized_cif, atoms)
    
    energy = atoms.get_potential_energy()
    volume = atoms.get_volume()
    a, b, c, alpha, beta, gamma = atoms.get_cell().cellpar()
    
    print(f"  Completed P = {pressure_str} | E = {energy:.6f} eV | V = {volume:.3f} Å³ | a = {a:.4f} Å, b = {b:.4f} Å, c = {c:.4f} Å, γ = {gamma:.2f}°")
    
    return {
        "Direction": direction,
        "Pressure_GPa": pressure_gpa,
        "Energy_eV": energy,
        "Energy_per_atom_eV": energy / len(atoms),
        "Volume_ang3": volume,
        "a_ang": a,
        "b_ang": b,
        "c_ang": c,
        "alpha_deg": alpha,
        "beta_deg": beta,
        "gamma_deg": gamma,
        "c_over_a": c / a
    }, atoms

# ============================================================================
# Main Execution Loop
# ============================================================================
results = []
initial_structure = STRUCTURE_PATH

print("\n" + "=" * 80)
print(f"Starting AFI Compression Cycle (0.0 -> 5.0 GPa) from {initial_structure.name}")
print("=" * 80)

current_atoms = read(initial_structure)
current_atoms.calc = calc

# 1. Compression Branch
for p in PRESSURES_COMPRESSION:
    res, current_atoms = run_two_stage_optimization(
        atoms=current_atoms.copy(),
        pressure_gpa=p,
        direction="compression",
        out_dir=OUTPUT_COMP_DIR
    )
    current_atoms.calc = calc
    results.append(res)

print("\n" + "=" * 80)
print(f"Starting AFI Decompression Cycle (5.0 -> 0.0 GPa) from Compressed State")
print("=" * 80)

# 2. Decompression Branch (starts from compressed state at 5.0 GPa)
for p in PRESSURES_DECOMPRESSION:
    res, current_atoms = run_two_stage_optimization(
        atoms=current_atoms.copy(),
        pressure_gpa=p,
        direction="decompression",
        out_dir=OUTPUT_DECOMP_DIR
    )
    current_atoms.calc = calc
    results.append(res)

# ============================================================================
# Export Summary TSV
# ============================================================================
df_results = pd.DataFrame(results)
summary_tsv = OUTPUT_DIR / "AFI_fire_rfo_sym_summary.tsv"
df_results.to_csv(summary_tsv, sep="\t", index=False)

print("\n" + "=" * 80)
print(f"AFI (FIRE+RFO, FixSymmetry) run completed successfully!")
print(f"Summary table saved to: {summary_tsv}")
print("=" * 80)
