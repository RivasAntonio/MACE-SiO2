#!/usr/bin/env python3
"""
Process Test 03 LTA Phonon DOS from Drive-MACE-SiO2/raw/.

Reads:
  - raw/mlff_runs/{DeepMD,MACE-SiO2,MACE-m0}/Test_03_Phonons/LTA/outputs_phonons/1x1x1/LTA_RFO_phonopy_1x1x1_dos.dat

Writes (to data/T03_phonons/):
  - LTA_RFO_phonopy_1x1x1_dos_{DeepMD,MACE-SiO2,MACE-m0}.dat
  - T03_phonons_lorentzian_200_600.tsv
"""

import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

THZ_TO_CMINV = 33.35641
GAMMA_CM = 20.0


def parse_primitive_atoms(dat_path: Path, freq_thz: np.ndarray, dos_raw: np.ndarray) -> int:
    """Parse primitive-cell atom count from header, falling back to DOS integral / 3."""
    with open(dat_path, "r") as f:
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            m = re.search(r"Primitive atoms\s*:\s*(\d+)", line)
            if m:
                return int(m.group(1))
    return max(1, int(round(np.trapezoid(dos_raw, freq_thz) / 3.0)))


def lorentzian_broaden(y: np.ndarray, dx: float, gamma: float) -> np.ndarray:
    if dx == 0 or len(y) < 3:
        return y
    half_width = int(max(5, np.ceil(50 * gamma / abs(dx))))
    x = np.arange(-half_width, half_width + 1) * dx
    kernel = (gamma / np.pi) / (x ** 2 + gamma ** 2)
    kernel /= kernel.sum()
    return fftconvolve(y, kernel, mode="same")


def main():
    out_dir = DATA_DIR / "T03_phonons"
    out_dir.mkdir(parents=True, exist_ok=True)

    freq_grid = np.linspace(200.0, 600.0, 2001)
    df_out = pd.DataFrame({"Frequency_cm1": freq_grid})

    for model in ["DeepMD", "MACE-SiO2", "MACE-m0"]:
        src = (
            RAW_DIR
            / "mlff_runs"
            / model
            / "Test_03_Phonons"
            / "LTA"
            / "outputs_phonons"
            / "1x1x1"
            / "LTA_RFO_phonopy_1x1x1_dos.dat"
        )
        dst = out_dir / f"LTA_RFO_phonopy_1x1x1_dos_{model}.dat"
        shutil.copy2(src, dst)

        src_pdos = src.with_name("LTA_RFO_phonopy_1x1x1_pdos.dat")
        dst_pdos = out_dir / f"LTA_RFO_phonopy_1x1x1_pdos_{model}.dat"
        if src_pdos.exists():
            shutil.copy2(src_pdos, dst_pdos)

        pdata = np.loadtxt(dst_pdos, comments="#")
        freq_thz = pdata[:, 0]
        freq_cm = freq_thz * THZ_TO_CMINV
        tot_raw = pdata[:, 1] + pdata[:, 2]
        n_prim = parse_primitive_atoms(dst_pdos, freq_thz, tot_raw)
        dos_per_atom = tot_raw / n_prim
        mask = (freq_cm >= 200.0) & (freq_cm <= 600.0)
        df_out[model] = np.interp(freq_grid, freq_cm[mask], dos_per_atom[mask])

    out_tsv = out_dir / "T03_phonons_lorentzian_200_600.tsv"
    df_out.to_csv(out_tsv, sep="\t", index=False, float_format="%.6e")
    print(f"Wrote T03_phonons_lorentzian_200_600.tsv ({len(df_out)} rows) and 3 .dat files")


if __name__ == "__main__":
    main()
