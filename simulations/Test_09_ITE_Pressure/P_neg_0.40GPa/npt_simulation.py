"""
Test 09: Anisotropic MTK NPT Simulation for ITE Zeolite at P = -0.40 GPa (Tests).

Simulation specifications:
  - Initial configuration: ITE at P = -0.40 GPa from DFT dataset (384 atoms)
  - Pressure: -0.40 GPa (matching DFT simulation pressure)
  - Temperature: 450 K (matching DFT MDNPT450 protocol)
  - Duration: 50 ps (50,000 steps)
  - Time step: dt = 1.0 fs
  - Sampling interval: Every 10 fs (loginterval = 10)
  - Barostat: Anisotropic Martyna-Tobias-Klein (MTKNPT)
  - Thermostat damping time (tdamp): 100 fs
  - Barostat damping time (pdamp): 1000 fs
"""

from pathlib import Path
import logging
import sys
import time

from ase.io import read
from ase.md.nose_hoover_chain import MTKNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.units import fs, GPa
# Calculator import here


# ===============================
# Paths & Settings
# ===============================
SCRIPT_DIR = Path(__file__).resolve().parent
INITIAL_STRUCTURE = SCRIPT_DIR / "ITE.cif"
OUTPUT_BASE = SCRIPT_DIR / "outputs_npt_simulation"
OUTPUT_BASE.mkdir(exist_ok=True)

if not INITIAL_STRUCTURE.exists():
    INITIAL_STRUCTURE = SCRIPT_DIR / "ITE.xyz"

# ===============================
# Logging Setup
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
# Simulation Parameters
# ===============================
TIMESTEP = 1.0 * fs          # dt = 1 fs
TEMPERATURE = 450.0          # T = 450 K
PRESSURE_GPA = -0.40         # P = -0.40 GPa
PRESSURE_AU = PRESSURE_GPA * GPa

TAU_T = 100.0 * fs           # Thermostat time = 100 fs
TAU_P = 1000.0 * fs          # Barostat thermostat time = 1000 fs

RUN_TIME_PS = 50.0           # Total time = 50 ps
TOTAL_STEPS = int(RUN_TIME_PS * 1000 / (TIMESTEP / fs))  # 50,000 steps
LOGINTERVAL = 10             # Save every 10 fs (every 10 steps)

# ===============================
# Calculator Initialization
# ===============================
logger.info("=" * 80)
calc = None # Replace with calculator
logger.info("=" * 80)

# ===============================
# Load Structure & Thermalize
# ===============================
logger.info(f"Loading initial structure from {INITIAL_STRUCTURE}...")
atoms = read(str(INITIAL_STRUCTURE))
if calc is not None:
    atoms.calc = calc

logger.info(f"Number of atoms: {len(atoms)} (Volume: {atoms.get_volume():.3f} Å³)")
logger.info(f"Initial cell lengths: {atoms.get_cell().lengths().round(3)}")

logger.info(f"Initializing velocities at {TEMPERATURE:.1f} K...")
MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE)
Stationary(atoms)

# ===============================
# Setup Anisotropic MTK NPT
# ===============================
logger.info("=" * 80)
logger.info(f"Starting Anisotropic MTKNPT simulation at T = {TEMPERATURE:.1f} K, P = {PRESSURE_GPA:+.2f} GPa")
logger.info(f"Duration: {RUN_TIME_PS:.1f} ps ({TOTAL_STEPS} steps), dt = {TIMESTEP/fs:.1f} fs, Loginterval = {LOGINTERVAL*TIMESTEP/fs:.1f} fs")
logger.info(f"Thermostat tdamp = {TAU_T/fs:.1f} fs, Barostat pdamp = {TAU_P/fs:.1f} fs")
logger.info("=" * 80)

traj_file = OUTPUT_BASE / "npt_50ps.traj"
log_file = OUTPUT_BASE / "npt_50ps.log"

dyn = MTKNPT(
    atoms,
    timestep=TIMESTEP,
    temperature_K=TEMPERATURE,
    pressure_au=PRESSURE_AU,
    tdamp=TAU_T,
    pdamp=TAU_P,
    logfile=str(log_file),
    trajectory=str(traj_file),
    loginterval=LOGINTERVAL,
)

t_start = time.perf_counter()
last_step = 0
last_time = t_start


def log_progress():
    global last_step, last_time
    curr_step = dyn.nsteps
    curr_time = time.perf_counter()
    dt_sec = curr_time - last_time
    d_steps = curr_step - last_step
    
    if dt_sec > 0 and d_steps > 0:
        sim_time_ns = (d_steps * (TIMESTEP / fs)) / 1e6
        perf_ns_day = sim_time_ns / (dt_sec / 86400.0)
        vol = atoms.get_volume()
        logger.info(
            f"Step {curr_step:6d}/{TOTAL_STEPS} | "
            f"Progress: {(curr_step/TOTAL_STEPS)*100:5.1f}% | "
            f"Vol: {vol:8.2f} Å³ | "
            f"Speed: {perf_ns_day:7.2f} ns/day"
        )
    last_step = curr_step
    last_time = curr_time


dyn.attach(log_progress, interval=1000)

# Run simulation
dyn.run(TOTAL_STEPS)

t_end = time.perf_counter()
total_sec = t_end - t_start
total_ns = (TOTAL_STEPS * (TIMESTEP / fs)) / 1e6
overall_ns_day = total_ns / (total_sec / 86400.0)

logger.info("=" * 80)
logger.info("Simulation completed successfully!")
logger.info(f"Total simulated time: {RUN_TIME_PS:.1f} ps")
logger.info(f"Wall-clock elapsed time: {total_sec:.2f} s ({total_sec/60:.2f} min)")
logger.info(f"Overall performance: {overall_ns_day:.2f} ns/day")
logger.info(f"Trajectory saved to: {traj_file}")
logger.info(f"Thermodynamic log saved to: {log_file}")
logger.info("=" * 80)
