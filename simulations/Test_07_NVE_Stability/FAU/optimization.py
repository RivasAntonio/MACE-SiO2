"""
Geometry optimization of FAU cif structure using MLFF model.
"""
from pathlib import Path
from ase.io import read, write
from ase.optimize import BFGS
from ase.filters import FrechetCellFilter
from ase import units
from mace.calculators import MACECalculator

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = "/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/mace_agnesi_medium.model"
_cif_files = list(Path(__file__).resolve().parent.glob("*.cif"))
if not _cif_files:
    raise FileNotFoundError("No .cif file found in the script directory.")
STRUCTURE_PATH = _cif_files[0]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_optimization"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load structure and model
atoms = read(STRUCTURE_PATH)

calc = MACECalculator(
    model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float64",
    enable_cueq=True
)
atoms.calc = calc

# Apply pressure (0.0 bar)
pressure = 0.0 * units.bar
sf = FrechetCellFilter(atoms, scalar_pressure=pressure)

# Optimize
optimizer = BFGS(
    sf,
    trajectory=str(OUTPUT_DIR / "optimization.traj"),
    logfile=str(OUTPUT_DIR / "optimization.log")
)
optimizer.run(fmax=0.0001)

# Save optimized structure
write(OUTPUT_DIR / "optimized.xyz", atoms)
write(OUTPUT_DIR / "optimized.cif", atoms)

print(f"Optimization complete. Final energy: {atoms.get_potential_energy():.6f} eV")
