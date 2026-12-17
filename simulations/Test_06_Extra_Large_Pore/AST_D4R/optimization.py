"""
Geometry optimization of D4R zeolites using MLFF models.
Supports multi-cluster deployment (C3UPO, QMUL/andrena, local).
"""
from pathlib import Path
from ase.io import read, write
from ase.optimize import BFGS
from ase.filters import FrechetCellFilter
from ase import units

BASE_DIR = Path(__file__).resolve().parent.parent.parent

CANDIDATE_MODEL_PATHS = [
    # C3UPO
    Path("/mnt/beegfs/FQM205/arivbla1/calculations/mace/models-usage/zeolites/new_calculations/models/zeolite.model"),
    # QMUL / andrena
    Path("/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/zeolite.model"),
    # Local fallback
    BASE_DIR / "Models" / "zeolite.model",
    Path("zeolite.model"),
]

def resolve_model_path():
    for p in CANDIDATE_MODEL_PATHS:
        if p.exists():
            return p
    return CANDIDATE_MODEL_PATHS[0]

MODEL_PATH = resolve_model_path()

_cif_files = list(Path(__file__).resolve().parent.glob("*.cif"))
if not _cif_files:
    raise FileNotFoundError("No .cif file found in the script directory.")
STRUCTURE_PATH = _cif_files[0]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_optimization"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load structure and model
atoms = read(STRUCTURE_PATH)

"""
For MACE calculations:
from mace.calculators import MACECalculator
calc = MACECalculator(model_paths=str(MODEL_PATH), device="cuda", default_dtype="float64", enable_cueq=True, head='target_head')

For DeepMD calculations:
from deepmd.calculator import DP
calc = DP(model=str(MODEL_PATH))
"""

atoms.calc = calc

atm = 101325 * units.Pascal
sf = FrechetCellFilter(atoms, scalar_pressure=atm)

optimizer = BFGS(sf, trajectory=str(OUTPUT_DIR / "optimization.traj"), logfile=str(OUTPUT_DIR / "optimization.log"))
optimizer.run(fmax=0.001)

write(OUTPUT_DIR / "optimized.xyz", atoms)
write(OUTPUT_DIR / "optimized.cif", atoms)
print(f"Optimization complete. Final energy: {atoms.get_potential_energy():.6f} eV")
