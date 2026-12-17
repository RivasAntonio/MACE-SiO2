import numpy as np
import torch
import os
import glob
import matplotlib.pyplot as plt
from ase.io import read, write
from ase.optimize import BFGS
from ase.filters import FrechetCellFilter
from ase import Atoms
from mace.calculators import MACECalculator
from deepmd.calculator import DP
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

# ==========================================
# 1. GLOBAL CONFIGURATION
# ==========================================
FMAX_RELAX = 1e-6 
SUPERCELL_SIZES = [1] # If your GPU has enough memory, you can use 222, 333 supercells 
DISPLACEMENT = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RELAX_DIR = "outputs_relaxation"
PHONON_DIR = "outputs_phonons"
os.makedirs(RELAX_DIR, exist_ok=True)
os.makedirs(PHONON_DIR, exist_ok=True)

# Detección del CIF original
cif_files = glob.glob("*.cif")
if not cif_files:
    raise RuntimeError("CIF file not found.")
cif_input = cif_files[0]
struct_name = os.path.splitext(cif_input)[0]

# Archivos de salida esperados de  relajación
relaxed_cif_path = f"{RELAX_DIR}/{struct_name}_relaxed.cif"
relaxed_xyz_path = f"{RELAX_DIR}/{struct_name}_relaxed.xyz"

"""For MACE calculations:

calc = MACECalculator(model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float64",
    enable_cueq=True,
    head='target_head'
)

For DeepMD calculations:

calc = DP(model=str(MODEL_PATH))
"""
# ==========================================
# 2. RELAJACIÓN INTELIGENTE (Omitir si existe)
# ==========================================
if os.path.exists(relaxed_cif_path):
    print(f"\n[1/3] Relaxed structure found: {relaxed_cif_path}")
    print("      Skipping minimization...")
    atoms = read(relaxed_cif_path)
else:
    print(f"\n[1/3] No relaxed structure found. Starting minimization with MACE...")
    atoms = read(cif_input)
    atoms.calc = calc

    relaxed_container = FrechetCellFilter(atoms)
    opt = BFGS(relaxed_container, 
               logfile=f"{RELAX_DIR}/{struct_name}_relax.log",
               trajectory=f"{RELAX_DIR}/{struct_name}_relax.traj")
    opt.run(fmax=FMAX_RELAX)

    write(relaxed_cif_path, atoms)
    write(relaxed_xyz_path, atoms)
    print("      Minimization complete and saved.")

# ==========================================
# 3. BUCLE DE FONONES (Configuración Original)
# ==========================================
print(f"\n[2/3] Starting phonon calculations for {struct_name}...")

# OJO: phonopy_atoms se alimenta de la estructura 'atoms' (que ahora está minimizada)
phonopy_atoms = PhonopyAtoms(
    symbols=atoms.get_chemical_symbols(),
    cell=atoms.get_cell(),
    scaled_positions=atoms.get_scaled_positions()
)

dos_data_files = {}

for N in SUPERCELL_SIZES:
    tag = f"{N}x{N}x{N}"
    current_outdir = f"{PHONON_DIR}/{tag}"
    os.makedirs(current_outdir, exist_ok=True)
    
    print(f"\n>>> Working on supercell {tag}...")
    
    phonon = Phonopy(phonopy_atoms, np.diag([N, N, N]))
    phonon.generate_displacements(distance=DISPLACEMENT)
    
    supercells = phonon.supercells_with_displacements
    print(f"    Displacements: {len(supercells)}")
    
    all_forces = []
    for i, sc in enumerate(supercells):
        print(f"    Computing forces {i+1}/{len(supercells)}", end="\r")
        ase_sc = Atoms(symbols=sc.symbols, cell=sc.cell, 
                       scaled_positions=sc.scaled_positions, pbc=True)
        ase_sc.calc = calc
        all_forces.append(ase_sc.get_forces())
        if DEVICE == "cuda": torch.cuda.empty_cache()
    print() 

    phonon.forces = all_forces
    phonon.produce_force_constants()
    
    phonon.save(
        settings={"force_constants": True},
        filename=f"{current_outdir}/{struct_name}_phonopy_{tag}.yaml"
    )
    
"""    phonon.run_mesh([12, 12, 12], with_eigenvectors=True, is_mesh_symmetry=False)
    
    # --- DOS ---
    phonon.run_total_dos()
    dos_path = f"{current_outdir}/{struct_name}_total_dos_{tag}.dat"
    phonon.write_total_dos(filename=dos_path)
    dos_data_files[N] = dos_path"""


print("\n--- Script completed successfully ---")
