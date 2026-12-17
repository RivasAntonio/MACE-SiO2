"""
NVE Stability protocol for FAU zeolite structure using MLFF model.
Protocol:
  1. Isotropic MTK NPT at 300 K, P = 0 bar for 100 ps (log/traj saved every 10 fs)
  2. NHC NVT at 300 K for 400 ps (log/traj saved every 10 fs)
  3. NVE for 10 ns (traj saved every 1 ps, log file saved every 1 fs)

Performance (ns/day) is measured and logged periodically and at the end of each stage.
"""
from pathlib import Path
import logging
import sys
import time

from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.nose_hoover_chain import IsotropicMTKNPT, NoseHooverChainNVT
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.units import fs, Pascal
from mace.calculators import MACECalculator

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = "/data/home/qp252984/calculations/mace/zeolites/Extra-Large-Pore/Models/mace_agnesi_medium.model"

OPTIMIZED_STRUCTURE = (
    Path(__file__).resolve().parent / "outputs_optimization" / "optimized.cif"
)
OUTPUT_BASE = Path(__file__).resolve().parent / "outputs_nve_simulation"
OUTPUT_BASE.mkdir(exist_ok=True)

if not OPTIMIZED_STRUCTURE.exists():
    raise FileNotFoundError(
        f"Optimized structure not found at {OPTIMIZED_STRUCTURE}. "
        "Run optimization.py first."
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUT_BASE / "md_protocol.log"),
    ],
)
logger = logging.getLogger(__name__)


def report_performance(stage_name, num_steps, timestep_fs, wall_time_sec):
    sim_ns = (num_steps * timestep_fs) / 1e6
    ns_per_day = (sim_ns / wall_time_sec) * 86400.0 if wall_time_sec > 0 else 0.0
    logger.info(
        f"[Performance] {stage_name}: {sim_ns:.3f} ns simulated in {wall_time_sec:.2f} s "
        f"({ns_per_day:.2f} ns/day)"
    )
    return ns_per_day


class SpeedLogger:
    def __init__(self, dyn, timestep_fs, log_interval_steps=100000):
        self.dyn = dyn
        self.timestep_fs = timestep_fs
        self.log_interval_steps = log_interval_steps
        self.t0 = time.time()
        self.last_step = 0
        self.last_time = self.t0

    def __call__(self):
        step = self.dyn.nsteps
        if step == 0 or step % self.log_interval_steps != 0:
            return
        now = time.time()
        dt_wall = now - self.last_time
        d_steps = step - self.last_step
        if dt_wall > 0:
            ns_sim = (d_steps * self.timestep_fs) / 1e6
            speed_ns_per_day = (ns_sim / dt_wall) * 86400.0
            logger.info(
                f"[Benchmark] Step {step} | "
                f"Interval speed: {speed_ns_per_day:.2f} ns/day | "
                f"Wall time: {dt_wall:.1f} s"
            )
        self.last_step = step
        self.last_time = now


# Calculator setup
logger.info("Initializing calculator...")
calc = MACECalculator(
    model_paths=str(MODEL_PATH),
    device="cuda",
    default_dtype="float64",
    enable_cueq=True
)

# Load optimized structure
atoms = read(str(OPTIMIZED_STRUCTURE))
atoms.calc = calc

# Initial velocity distribution at 300 K
MaxwellBoltzmannDistribution(atoms, temperature_K=300.0)
Stationary(atoms)

# MD Parameters
TIMESTEP = 1.0 * fs
TAU_T = 100 * fs
TAU_P = 1000 * fs
PRESSURE_0 = 0.0 * Pascal

# =========================================================
# Stage 1: Isotropic MTK NPT (100 ps, P=0 bar, traj/log every 10 fs)
# =========================================================
logger.info("=" * 80)
logger.info("Starting Stage 1: Isotropic MTK NPT (100 ps, P=0 bar)")
logger.info("=" * 80)

steps_npt = int(100 * 1000 / (TIMESTEP / fs))  # 100,000 steps

dyn_npt = IsotropicMTKNPT(
    atoms,
    timestep=TIMESTEP,
    temperature_K=300.0,
    pressure_au=PRESSURE_0,
    tdamp=TAU_T,
    pdamp=TAU_P,
    logfile=str(OUTPUT_BASE / "npt_100ps.log"),
    trajectory=str(OUTPUT_BASE / "npt_100ps.traj"),
    loginterval=10  # Save every 10 fs
)

t0 = time.time()
dyn_npt.run(steps_npt)
t1 = time.time()

write(OUTPUT_BASE / "npt_final.cif", atoms)
report_performance("Stage 1 (NPT)", steps_npt, TIMESTEP / fs, t1 - t0)

# =========================================================
# Stage 2: NHC NVT (400 ps, T=300 K, traj/log every 10 fs)
# =========================================================
logger.info("=" * 80)
logger.info("Starting Stage 2: NHC NVT (400 ps, T=300 K)")
logger.info("=" * 80)

steps_nvt = int(400 * 1000 / (TIMESTEP / fs))  # 400,000 steps

dyn_nvt = NoseHooverChainNVT(
    atoms,
    timestep=TIMESTEP,
    temperature_K=300.0,
    tdamp=TAU_T,
    logfile=str(OUTPUT_BASE / "nvt_400ps.log"),
    trajectory=str(OUTPUT_BASE / "nvt_400ps.traj"),
    loginterval=10  # Save every 10 fs
)

t0 = time.time()
dyn_nvt.run(steps_nvt)
t1 = time.time()

write(OUTPUT_BASE / "nvt_final.cif", atoms)
report_performance("Stage 2 (NVT)", steps_nvt, TIMESTEP / fs, t1 - t0)

# =========================================================
# Stage 3: NVE (10 ns, traj every 1 ps, log every 1 fs)
# =========================================================
logger.info("=" * 80)
logger.info("Starting Stage 3: NVE (10 ns)")
logger.info("=" * 80)

steps_nve = int(10000 * 1000 / (TIMESTEP / fs))  # 10,000,000 steps

dyn_nve = VelocityVerlet(
    atoms,
    timestep=TIMESTEP,
    logfile=str(OUTPUT_BASE / "nve_10ns.log"),
    loginterval=1  # Save log file every 1 fs
)

nve_traj = Trajectory(str(OUTPUT_BASE / "nve_10ns.traj"), "w", atoms)
dyn_nve.attach(nve_traj, interval=1000)  # Save trajectory every 1 ps (1000 fs)

speed_logger = SpeedLogger(dyn_nve, TIMESTEP / fs, log_interval_steps=100000)
dyn_nve.attach(speed_logger, interval=100000)

t0 = time.time()
dyn_nve.run(steps_nve)
t1 = time.time()

write(OUTPUT_BASE / "nve_final.cif", atoms)
report_performance("Stage 3 (NVE)", steps_nve, TIMESTEP / fs, t1 - t0)

logger.info("=" * 80)
logger.info("All NVE stability stages completed successfully.")
logger.info("=" * 80)
