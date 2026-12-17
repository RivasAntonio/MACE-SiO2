"""
NPT Molecular Dynamics of AFI using MACE model.
Focus: Sampling Si-O-Si angle evolution.
UPDATES:
- Integrator: Parrinello-Rahman (NPT) for correct ensemble sampling.
- Precision: float32 (Faster, sufficient for thermal MD).
- Timestep: 1.0 fs.
- Cell: Fully flexible (Triclinic/mask=None).
"""
from pathlib import Path
import time
from ase.io import read, write
from ase.md.npt import NPT
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase import units
from mace.calculators import MACECalculator

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "zeolite.model"
STRUCTURE_PATH = Path(__file__).resolve().parent / "./outputs_optimization/optimized.xyz"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_md_AFI"
OUTPUT_DIR.mkdir(exist_ok=True)

# MD parameters
TEMPERATURE = 300     # K
TIMESTEP = 1.0        # fs

# Ajustamos pasos para tiempos razonables con el nuevo timestep
# 200 ps de equilibrado (suficiente para relajar el barostato)
EQUIL_STEPS = 200000   
# 1.0ns de producción (Buen muestreo para distribución de ángulos)
PROD_STEPS = 1000000   
SAVE_INTERVAL = 100   # Guardar cada 0.1 ps

# --- Parámetros Parrinello-Rahman ---
PRESSURE = 0.0 * units.bar
#TTIME = 100 * units.fs      # Termostato
#PTIME = 1000 * units.fs      # Barostato
## Módulo de Bulk estimado para Zeolitas silíceas (~18-20 GPa es seguro)
#BULK_MODULUS = 18.0 * units.GPa 
#PFACTOR = BULK_MODULUS * (PTIME ** 2)

# Path to equilibrated structure
EQUILIBRATED_PATH = OUTPUT_DIR / f"equilibrated_{TEMPERATURE}K.xyz"

# Check if equilibrated structure exists
if EQUILIBRATED_PATH.exists():
    print(f"\n{'='*50}")
    print(f"LOADING EQUILIBRATED STRUCTURE")
    print(f"{'='*50}")
    print(f"Found: {EQUILIBRATED_PATH}")
    atoms = read(EQUILIBRATED_PATH)
    skip_equilibration = True
else:
    print(f"\n{'='*50}")
    print(f"NO EQUILIBRATED STRUCTURE FOUND")
    print(f"{'='*50}")
    print(f"Loading optimized structure: {STRUCTURE_PATH}")
    atoms = read(STRUCTURE_PATH)
    
    current_cellpar = atoms.get_cell_lengths_and_angles()
    atoms.set_cell(current_cellpar, scale_atoms=True)
    skip_equilibration = False

# CAMBIO 4: float32 para velocidad
calc = MACECalculator(model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float32",
    enable_cueq=True,
    head='target_head'
)
atoms.calc = calc
n_atoms = len(atoms)

# Start timing
start_time = time.time()
total_steps = 0

print(f"\n{'='*50}")
print(f"Temperature: {TEMPERATURE} K | AFI Framework")
print(f"{'='*50}")

# --- Equilibration phase ---
if not skip_equilibration:
    print(f"\n{'='*50}")
    print(f"EQUILIBRATION PHASE")
    print(f"{'='*50}")
    
    # Set velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=10)
    Stationary(atoms)
    ZeroRotation(atoms)

    dyn_equil = IsotropicMTKNPT(atoms,
                                timestep=TIMESTEP * units.fs,
                                temperature_K=TEMPERATURE,
                                pressure_au=PRESSURE,
                                tdamp=100 * units.fs,
                                pdamp=1000 * units.fs,
                                logfile=str(OUTPUT_DIR / f"equil_npt{TEMPERATURE}K.log"),
                                loginterval=SAVE_INTERVAL,
                                trajectory=str(OUTPUT_DIR / f"equil_npt{TEMPERATURE}K.traj"))

    print(f"  Equilibration: {EQUIL_STEPS} steps ({EQUIL_STEPS * TIMESTEP / 1000:.1f} ps)")
    dyn_equil.run(EQUIL_STEPS)
    total_steps += EQUIL_STEPS
    
    # Save equilibrated structure
    write(EQUILIBRATED_PATH, atoms)
    print(f"  ✓ Equilibrated structure saved: {EQUILIBRATED_PATH}")
else:
    print(f"  ⏭  Skipping equilibration (using existing equilibrated structure)")
    # Set velocities for production
    MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE)
    Stationary(atoms)
    ZeroRotation(atoms)

# --- Production phase ---
print(f"\n{'='*50}")
print(f"PRODUCTION PHASE")
print(f"{'='*50}")

dyn_prod = Langevin(atoms,
                     timestep=TIMESTEP * units.fs,
                     temperature_K=TEMPERATURE, 
                     friction=0.01,
                     logfile=str(OUTPUT_DIR / f"prod_nvt{TEMPERATURE}K.log"), 
                     loginterval=SAVE_INTERVAL, 
                     trajectory=str(OUTPUT_DIR / f"prod_nvt{TEMPERATURE}K.traj"))

print(f"  Production: {PROD_STEPS} steps ({PROD_STEPS * TIMESTEP / 1000:.1f} ps)")
dyn_prod.run(PROD_STEPS)
total_steps += PROD_STEPS

print(f"  Completed. Volume: {atoms.get_volume():.2f} A^3")

# End timing
end_time = time.time()
total_time_s = end_time - start_time
ns_per_day = (total_steps * TIMESTEP / 1e6) / (total_time_s / 86400)

print(f"\n{'='*50}")
print(f"MD COMPLETE")
print(f"Total simulation time: {total_steps * TIMESTEP / 1000:.1f} ps")
print(f"Performance: {ns_per_day:.3f} ns/day")