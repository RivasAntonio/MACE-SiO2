"""
Thermal expansion MD using MACE.

Independent isotropic NPT simulations at:
    - 10 K  (200 ps)
    - 300 K (300 ps)
    - 800 K (1000 ps)

Each simulation starts from the optimized structure.
"""

from pathlib import Path
import logging
import sys

from ase.io import read
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
)
from ase.units import fs, Pascal
from mace.calculators import MACECalculator
from deepmd.calculator import DP


# ===============================
# Paths
# ===============================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = "PATH_TO_YOUR_MODEL"

OPTIMIZED_STRUCTURE = (
    Path(__file__).resolve().parent
    / "outputs_optimization"
    / "optimized.cif"
)

OUTPUT_BASE = Path(__file__).resolve().parent / "outputs_stability"
OUTPUT_BASE.mkdir(exist_ok=True)

if not OPTIMIZED_STRUCTURE.exists():
    raise FileNotFoundError(
        f"Optimized structure not found at {OPTIMIZED_STRUCTURE}. "
        "Run optimization.py first."
    )

# ===============================
# Logging
# ===============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUT_BASE / "md_protocol.log"),
    ],
)

logger = logging.getLogger(__name__)

# ===============================
# MD parameters
# ===============================

TIMESTEP = 0.5 * fs

TAU_T = 250 * fs
TAU_P = 5000 * fs

ATM = 101325 * Pascal

TEMPERATURE_RUNS = {
    10.0: 200,  
    300.0: 300, 
    800.0: 500, 
}

LOGINTERVAL = 1000

# =========================================================
# Calculator
# =========================================================

logger.info("Initializing calculator...")

"""
For MACE calculations:

calc = MACECalculator(
    model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float64",
    enable_cueq=True,
    head="target_head"
)
"""

"""
For DeepMD calculations:

calc = DP(model=str(MODEL_PATH))
"""

# =========================================================
# Independent NPT runs
# =========================================================

for temperature, run_time_ps in TEMPERATURE_RUNS.items():

    logger.info("=" * 80)
    logger.info(
        f"Starting simulation at {temperature:.0f} K "
        f"for {run_time_ps} ps"
    )
    logger.info("=" * 80)

    atoms = read(str(OPTIMIZED_STRUCTURE))
    atoms.calc = calc

    MaxwellBoltzmannDistribution(
        atoms,
        temperature_K=temperature,
    )
    Stationary(atoms)

    steps = int(
        run_time_ps * 1000 / (TIMESTEP / fs)
    )

    dyn = IsotropicMTKNPT(
        atoms,
        timestep=TIMESTEP,
        temperature_K=temperature,
        pressure_au=ATM,
        tdamp=TAU_T,
        pdamp=TAU_P,
        logfile=str(
            OUTPUT_BASE /
            f"npt_{temperature:.0f}K.log"
        ),
        trajectory=str(
            OUTPUT_BASE /
            f"npt_{temperature:.0f}K.traj"
        ),
        loginterval=LOGINTERVAL,
    )

    logger.info(
        f"Running {run_time_ps} ps "
        f"at {temperature:.0f} K "
        f"({steps} steps)"
    )

    dyn.run(steps)

    logger.info(
        f"Simulation at {temperature:.0f} K completed."
    )

logger.info("=" * 80)
logger.info("All simulations completed successfully.")
logger.info("=" * 80)