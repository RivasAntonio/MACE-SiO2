"""
Bulk modulus (anisotropic) MD — pressure sweep.
Reads the optimized structure produced by optimization.py.
Pressures: 10 equally-spaced points from 0 to 2.0 GPa.
Per pressure: 30 ps Langevin thermalisation (P=0 only) +
              100 ps NPT equilibration + 300 ps NPT production.
"""
import multiprocessing
from pathlib import Path
import numpy as np
from ase.io import read, write
from ase.md.nose_hoover_chain import MTKNPT
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, ZeroRotation
from ase.units import fs, GPa
from mace.calculators import MACECalculator
from deepmd.calculator import DP

# ===============================
# Paths
# ===============================

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH =  "PATH_TO_YOUR_MODEL"  # Replace with the actual path to your  model
OPTIMIZED_STRUCTURE = Path(__file__).resolve().parent / "outputs_optimization" / "optimized.cif"
OUTPUT_BASE = Path(__file__).resolve().parent / "outputs_bulk_modulus"
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

# ===============================
# Presión sweep: 0 → 2.0 GPa
# ===============================

PRESSURES = np.linspace(0, 2.0, 10)        # GPa
PRESSURES_eVA3 = PRESSURES * GPa           # eV/Å³

# ===============================
# Parámetros MD
# ===============================

timestep = 1.0 * fs
tau_T    = 100 * fs
tau_P    = 1000 * fs
N_EQUIL  = 100000   # 100 ps
N_PROD   = 300000   # 300 ps

# ===============================
# Barrido de presiones
# ===============================

for i, pressure in enumerate(PRESSURES_eVA3):
    P_str = f"{PRESSURES[i]:.2f}GPa"
    print(f"\n{'='*50}")
    print(f"  Presión: {P_str}")
    print(f"{'='*50}")

    out_dir = OUTPUT_BASE

    # Leer estructura optimizada (fresca para cada temperatura)
    atoms = read(str(OPTIMIZED_STRUCTURE))
    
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
    
    if i == 0:
        nvt = Langevin(
            atoms,
            timestep=timestep,
            temperature_K=300,  
            friction=0.01 / fs,
            logfile=str(out_dir / f"langevin_to_300K.log"),
            trajectory=str(out_dir / f"langevin_to_300K.traj"),
            loginterval=1000
        )
        nvt.run(30000)   

    dyn_eq = MTKNPT(
        atoms,
        timestep=timestep,
        temperature_K=300,
        pressure_au= pressure,
        tdamp=tau_T,
        pdamp=tau_P,
        logfile=str(out_dir / f"equil_{P_str}.log"),
        trajectory=str(out_dir / f"equil_{P_str}.traj"),
        loginterval=1000
    )
    dyn_eq.run(N_EQUIL)

    write(str(out_dir / f"equilibrated_{P_str}.cif"), atoms)

    # ---- NPT producción (300 ps) ----
    dyn_prod = MTKNPT(
        atoms,
        timestep=timestep,
        temperature_K=300,  
        pressure_au=pressure,
        tdamp=tau_T,
        pdamp=tau_P,
        logfile=str(out_dir / f"prod_{P_str}.log"),
        trajectory=str(out_dir / f"prod_{P_str}.traj"),
        loginterval=1000
    )
    dyn_prod.run(N_PROD)

    write(str(out_dir / f"final_{P_str}.cif"), atoms)
    print(f"  Listo: {P_str}")

print("\nBarrido de presiones completado.")