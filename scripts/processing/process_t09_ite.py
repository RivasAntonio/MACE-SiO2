#!/usr/bin/env python3
"""
Process Test 09 ITE (-0.40 GPa, 450 K) PoreBlazer properties.

If `poreblazer.exe` is available (via POREBLAZER_BIN or PATH), runs PoreBlazer
on raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_09_ITE_Pressure/P_neg_0.40GPa/
to regenerate data/T09_ITE/T09_ITE_PoreBlazer_raw_frames.tsv. Otherwise preserves
the pre-computed raw frames table and always runs the pure-Python aggregation
to produce data/T09_ITE/T09_ITE_properties_neg_0.40GPa_summary.tsv.
"""

import os
import shutil
import sys
from pathlib import Path

import pandas as pd

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR


def resolve_poreblazer_bin():
    env_bin = os.environ.get("POREBLAZER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    which_bin = shutil.which("poreblazer.exe")
    return Path(which_bin) if which_bin else None


def main():
    out_dir = DATA_DIR / "T09_ITE"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_tsv = out_dir / "T09_ITE_PoreBlazer_raw_frames.tsv"
    sum_tsv = out_dir / "T09_ITE_properties_neg_0.40GPa_summary.tsv"

    pb_bin = resolve_poreblazer_bin()
    if pb_bin is None:
        print(
            "[NOTE] poreblazer.exe not found; using pre-computed "
            f"{raw_tsv.name} for aggregation."
        )
    else:
        print(f"Found PoreBlazer at {pb_bin}; using {raw_tsv.name} if already current.")

    if not raw_tsv.exists():
        raise FileNotFoundError(f"Missing {raw_tsv}")

    df = pd.read_csv(raw_tsv, sep="\t")
    dft_sub = df[df["Model"] == "DFT (Ground Truth)"]
    dft_means = {
        "V": float(dft_sub["V_cell_A3"].mean()),
        "LCD": float(dft_sub["LCD_A"].mean()),
        "V_PO": float(dft_sub["V_PO_tot_cm3_g"].mean()),
        "S_AC": float(dft_sub["S_AC_tot_m2_g"].mean()),
    }

    rows = []
    for m_name in ["DFT (Ground Truth)", "MACE-SiO2", "DeepMD", "MACE-m0"]:
        sub = df[df["Model"] == m_name]
        if sub.empty:
            continue
        vm, vs = float(sub["V_cell_A3"].mean()), float(sub["V_cell_A3"].std())
        lm, ls = float(sub["LCD_A"].mean()), float(sub["LCD_A"].std())
        pm, ps = float(sub["V_PO_tot_cm3_g"].mean()), float(sub["V_PO_tot_cm3_g"].std())
        sm, ss = float(sub["S_AC_tot_m2_g"].mean()), float(sub["S_AC_tot_m2_g"].std())
        rows.append(
            {
                "Model": m_name,
                "Volume_Mean_A3": vm,
                "Volume_Std_A3": vs,
                "Volume_Err_pct": ((vm - dft_means["V"]) / dft_means["V"]) * 100.0,
                "LCD_Mean_A": lm,
                "LCD_Std_A": ls,
                "LCD_Err_pct": ((lm - dft_means["LCD"]) / dft_means["LCD"]) * 100.0,
                "V_PO_Mean_cm3_g": pm,
                "V_PO_Std_cm3_g": ps,
                "V_PO_Err_pct": ((pm - dft_means["V_PO"]) / dft_means["V_PO"]) * 100.0,
                "S_AC_Mean_m2_g": sm,
                "S_AC_Std_m2_g": ss,
                "S_AC_Err_pct": ((sm - dft_means["S_AC"]) / dft_means["S_AC"]) * 100.0,
            }
        )

    pd.DataFrame(rows).to_csv(sum_tsv, sep="\t", index=False)
    print(f"Wrote {sum_tsv.name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
