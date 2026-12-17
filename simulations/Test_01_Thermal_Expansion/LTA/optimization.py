"""
Geometry optimization of AFI (linear angles) using MACE model.
"""
from pathlib import Path
from ase.io import read, write
from ase.optimize import FIRE, BFGS
from ase.filters import FrechetCellFilter
from ase import units
from mace.calculators import MACECalculator
from deepmd.calculator import DP

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH =  "PATH_TO_YOUR_MODEL"  # Replace with the actual path to your  model
_cif_files = list(Path(__file__).resolve().parent.glob("*.cif"))
if not _cif_files:
    raise FileNotFoundError("No .cif file found in the script directory.")
STRUCTURE_PATH = _cif_files[0]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_optimization"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load structure and model
atoms = read(STRUCTURE_PATH)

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
atoms.calc = calc

# Apply pressure (1.0325 bar)
pressure = 1.0325 * units.bar  # Convert bar to eV/Å³
sf = FrechetCellFilter(atoms, scalar_pressure=pressure)

# Optimize
optimizer = BFGS(sf, trajectory=str(OUTPUT_DIR / "optimization.traj"), 
                  logfile=str(OUTPUT_DIR / "optimization.log"))
optimizer.run(fmax=0.0001)

# Save optimized structure
write(OUTPUT_DIR / "optimized.xyz", atoms)
write(OUTPUT_DIR / "optimized.cif", atoms)

print(f"Optimization complete. Final energy: {atoms.get_potential_energy():.6f} eV")

