"""
Thermal expansion (anisotropic) MD — temperature sweep using MACE model.
Updated: Sequential heating (Option 1). Reads structure once, thermalizes to T0,
and uses the output of each temperature step as the input for the next.
"""
from pathlib import Path
import numpy as np
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.nose_hoover_chain import MTKNPT
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.units import fs, bar
from mace.calculators import MACECalculator
#from deepmd.calculator import DP

TEMPERATURES = np.linspace(100, 300,10)
print(f"Temperatures: {TEMPERATURES}")

# ===============================
# Paths
# ===============================

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = "PATH_TO_YOUR_MODEL"  # Replace with the actual path to your model
OPTIMIZED_STRUCTURE = Path(__file__).resolve().parent / "outputs_optimization" / "optimized.cif"
OUTPUT_BASE = Path(__file__).resolve().parent / "outputs_thermal_expansion"
OUTPUT_BASE.mkdir(exist_ok=True)

if not OPTIMIZED_STRUCTURE.exists():
    raise FileNotFoundError(
        f"Optimized structure not found at {OPTIMIZED_STRUCTURE}. "
        "Run optimization.py first."
    )


# ===============================
# MD Parameters
# ===============================

timestep = 1.0 * fs
tau_T    = 100 * fs 
tau_P    = 1000 * fs
N_EQUIL  = 100000   # 50 ps
N_PROD   = 300000   # 150 ps

# =========================================================
# 1. Read optimized structure and initial thermalization
# =========================================================

atoms = read(str(OPTIMIZED_STRUCTURE))

atoms.set_pbc([True, True, True])
atoms.wrap()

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

T0 = TEMPERATURES[0]
T0_str = f"{T0:.0f}K"

print(f"\n{'='*50}")
print(f"  Thermalization initial (NVT Langevin) at {T0_str}...")
print(f"{'='*50}")

MaxwellBoltzmannDistribution(atoms, temperature_K=T0)
Stationary(atoms)

nvt = Langevin(
    atoms,
    timestep=timestep,
    temperature_K=T0,
    friction=0.01 / fs,
    logfile=str(OUTPUT_BASE / f"langevin_{T0_str}.log"),
    trajectory=str(OUTPUT_BASE / f"langevin_{T0_str}.traj"),
    loginterval=100
)

nvt.run(30000)   # 30 ps

# =========================================================
# 2. Temperature loop
# =========================================================

for temperature in TEMPERATURES:
    T_str = f"{temperature:.0f}K"
    print(f"\n{'='*50}")
    print(f"  NPT Dynamics at: {T_str}")
    print(f"{'='*50}")

    out_dir = OUTPUT_BASE

    dyn_eq = MTKNPT(
        atoms,
        timestep=timestep,
        temperature_K=temperature,
        pressure_au=0.0,
        tdamp=tau_T,
        pdamp=tau_P,
        logfile=str(out_dir / f"equil_{T_str}.log"),
        trajectory=str(out_dir / f"equil_{T_str}.traj"),
        loginterval=1000
    )
    
 
    dyn_eq.run(N_EQUIL)

    atoms.wrap()
    write(str(out_dir / f"equilibrated_{T_str}.cif"), atoms)

    dyn_prod = MTKNPT(
        atoms,
        timestep=timestep,
        temperature_K=temperature,
        pressure_au=0.0,
        tdamp=tau_T,
        pdamp=tau_P,
        logfile=str(out_dir / f"prod_{T_str}.log"),
        trajectory=str(out_dir / f"prod_{T_str}.traj"),
        loginterval=1000
    )
    
    dyn_prod.run(N_PROD)

    atoms.wrap()
    write(str(out_dir / f"final_{T_str}.cif"), atoms)
    print(f"  Done: {T_str}")

print("\nTemperature sweep completed successfully.")

