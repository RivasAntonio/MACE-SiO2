#!/usr/bin/env python3
"""
Process Test 07 FAU 10 ns NVE symplectic energy drift logs.

Reads:
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_07_NVE_Stability/FAU/outputs_nve_simulation/nve_10ns.log

Writes (to data/T07_NVE/):
  - T07_NVE_energy_drift_summary.tsv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

KB_EV_PER_K = 8.617333262e-5
TEMP_K = 300.0
KB_T_EV = KB_EV_PER_K * TEMP_K
N_ATOMS_FAU = 576


def main():
    out_dir = DATA_DIR / "T07_NVE"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model in ["MACE-SiO2", "DeepMD", "MACE-m0"]:
        log_path = (
            RAW_DIR
            / "mlff_runs"
            / model
            / "Test_07_NVE_Stability"
            / "FAU"
            / "outputs_nve_simulation"
            / "nve_10ns.log"
        )
        print(f"Reading {log_path}...")
        df = pd.read_csv(
            log_path,
            sep=r"\s+",
            skiprows=1,
            names=["Time_ps", "Etot_eV", "Epot_eV", "Ekin_eV", "Temp_K"],
            usecols=["Time_ps", "Etot_eV"],
            dtype=np.float64,
            engine="c",
        )
        t_ns = df["Time_ps"].to_numpy() / 1000.0
        etot = df["Etot_eV"].to_numpy()
        res = linregress(t_ns, etot)
        residuals = etot - (res.intercept + res.slope * t_ns)
        rms_mev_atom = float(np.sqrt(np.mean(residuals ** 2)) * 1000.0 / N_ATOMS_FAU)
        rows.append(
            {
                "Model": model,
                "N_atoms": N_ATOMS_FAU,
                "Simulation_Time_ns": float(t_ns[-1] - t_ns[0]),
                "Slope_eV_per_ns": float(res.slope),
                "Slope_err_eV_per_ns": float(res.stderr),
                "Drift_kBT_per_atom_per_ns": float(res.slope / (N_ATOMS_FAU * KB_T_EV)),
                "Drift_kBT_err": float(res.stderr / (N_ATOMS_FAU * KB_T_EV)),
                "RMS_Fluctuation_meV_per_atom": rms_mev_atom,
            }
        )

    out_tsv = out_dir / "T07_NVE_energy_drift_summary.tsv"
    pd.DataFrame(rows).to_csv(out_tsv, sep="\t", index=False)
    print(f"Wrote {out_tsv.name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
