#!/usr/bin/env python3
"""
Process Test 04 FAU room-temperature bulk modulus NPT trajectories.

Reads:
  - raw/mlff_runs/{DeepMD,MACE-SiO2,MACE-m0}/Test_04_Bulk_Modulus/FAU/outputs_bulk_modulus/prod_*GPa.traj

Writes (to data/T04_bulk_modulus/):
  - fau_bulk_modulus_fit_points_all_models.csv
  - fau_bulk_modulus_summary_all_models.csv
"""

import re
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from scipy.stats import linregress

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

DISCARD_FRACTION = 0.20


def _pressure_from_name(path: Path) -> float:
    m = re.search(r"(?:equil|prod)_([0-9]+(?:\.[0-9]+)?)GPa\.traj$", path.name)
    return float(m.group(1)) if m else np.nan


def main():
    out_dir = DATA_DIR / "T04_bulk_modulus"
    out_dir.mkdir(parents=True, exist_ok=True)

    point_rows = []
    summary_rows = []

    for model in ["DeepMD", "MACE-SiO2", "MACE-m0"]:
        bm_dir = RAW_DIR / "mlff_runs" / model / "Test_04_Bulk_Modulus" / "FAU" / "outputs_bulk_modulus"
        traj_files = sorted(bm_dir.glob("prod_*GPa.traj"), key=_pressure_from_name)
        pressures = []
        mean_vols = []
        for tf in traj_files:
            p_gpa = _pressure_from_name(tf)
            frames = ase.io.read(str(tf), index=":")
            n_total = len(frames)
            n_discard = int(round(n_total * DISCARD_FRACTION))
            used = frames[n_discard:]
            vols = np.array([a.get_volume() for a in used])
            n_used = len(vols)
            v_mean = float(vols.mean())
            v_std = float(vols.std(ddof=1))
            v_sem = float(v_std / np.sqrt(n_used))
            point_rows.append(
                {
                    "model": model,
                    "pressure_gpa": p_gpa,
                    "n_frames_total": n_total,
                    "n_frames_discarded": n_discard,
                    "n_frames_used": n_used,
                    "mean_volume_a3": v_mean,
                    "std_volume_a3": v_std,
                    "sem_volume_a3": v_sem,
                    "min_volume_a3": float(vols.min()),
                    "max_volume_a3": float(vols.max()),
                    "traj_path": f"raw/mlff_runs/{model}/Test_04_Bulk_Modulus/FAU/outputs_bulk_modulus/{tf.name}",
                }
            )
            pressures.append(p_gpa)
            mean_vols.append(v_mean)

        pressures = np.array(pressures)
        mean_vols = np.array(mean_vols)
        v0 = float(mean_vols[np.argmin(np.abs(pressures))])
        res = linregress(mean_vols, pressures)
        k0 = float(-v0 * res.slope)
        k0_err = float(v0 * res.stderr)
        summary_rows.append(
            {
                "model": model,
                "pressure_points": len(pressures),
                "reference_volume_a3": v0,
                "dP_dV_gpa_per_a3": float(res.slope),
                "bulk_modulus_gpa": k0,
                "bulk_modulus_error_gpa": k0_err,
                "fit_intercept_gpa": float(res.intercept),
                "r_squared": float(res.rvalue ** 2),
            }
        )

    pd.DataFrame(point_rows).to_csv(out_dir / "fau_bulk_modulus_fit_points_all_models.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out_dir / "fau_bulk_modulus_summary_all_models.csv", index=False)
    print(f"Wrote fau_bulk_modulus_fit_points_all_models.csv ({len(point_rows)} rows) and summary ({len(summary_rows)} rows)")


if __name__ == "__main__":
    main()
