"""
Geometry optimization of AFI (linear angles) using MACE model.
"""
from pathlib import Path
from ase.io import read, write
from ase.optimize import FIRE
from ase.filters import FrechetCellFilter
from ase import units
from mace.calculators import MACECalculator

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "zeolite.model"
STRUCTURE_PATH = BASE_DIR / "structures" / "AFI" / "linear" / "CONTCAR_AFI_MS_linear.vasp"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_optimization"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load structure and model
atoms = read(STRUCTURE_PATH)
calc = MACECalculator(model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float64",
    enable_cueq=True,
    head='target_head'
)

atoms.calc = calc

# Apply pressure (1.0325 bar)
pressure = 1.0325 * units.bar  # Convert bar to eV/Å³
sf = FrechetCellFilter(atoms, scalar_pressure=pressure)

# Optimize
optimizer = FIRE(sf, trajectory=str(OUTPUT_DIR / "optimization.traj"), 
                  logfile=str(OUTPUT_DIR / "optimization.log"))
optimizer.run(fmax=0.0005)

# Save optimized structure
write(OUTPUT_DIR / "optimized.xyz", atoms)
write(OUTPUT_DIR / "optimized.cif", atoms)

print(f"Optimization complete. Final energy: {atoms.get_potential_energy():.6f} eV")
