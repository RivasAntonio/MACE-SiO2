#!/usr/bin/env python3
"""
Optional PoreBlazer processing wrapper for the 728-structure compendium.

If `poreblazer.exe` is available (via POREBLAZER_BIN or PATH), runs PoreBlazer
across DFT and the 3 MLFF models and writes:
  data/T00_compendium_728/T10_3model_poreblazer_geometrical_properties_compendium.tsv

If `poreblazer.exe` is NOT installed, prints a notice and exits 0 while
preserving the pre-computed table in data/T00_compendium_728/.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import ase.io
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
    out_tsv = DATA_DIR / "T00_compendium_728" / "T10_3model_poreblazer_geometrical_properties_compendium.tsv"
    pb_bin = resolve_poreblazer_bin()
    if pb_bin is None:
        print(
            "[SKIP] poreblazer.exe not found (set POREBLAZER_BIN or add to PATH). "
            f"Preserving pre-computed {out_tsv}."
        )
        return

    geom_tsv = DATA_DIR / "T00_compendium_728" / "T10_3model_geometry_and_rings_summary.tsv"
    if not geom_tsv.exists():
        raise FileNotFoundError(f"Missing {geom_tsv}; run process_t00_compendium.py first.")

    pb_defaults = os.environ.get("POREBLAZER_DEFAULTS")
    pb_uff = os.environ.get("POREBLAZER_UFF")
    if not (pb_defaults and Path(pb_defaults).is_file() and pb_uff and Path(pb_uff).is_file()):
        print(
            "[SKIP] POREBLAZER_DEFAULTS / POREBLAZER_UFF not set. "
            f"Preserving pre-computed {out_tsv}."
        )
        return

    df_geom = pd.read_csv(geom_tsv, sep="\t")
    print(f"Found PoreBlazer binary at {pb_bin}; processing {len(df_geom)} structures...")

    records = []
    for _, row in df_geom.iterrows():
        p_label = row["Pressure_Label"]
        topo = row["Topology"]
        rec = {
            "Pressure_Label": p_label,
            "Pressure_GPa": row["Pressure_GPa"],
            "Topology": topo,
        }
        sources = {
            "DFT": RAW_DIR / "dft" / "by_pressure" / p_label / topo / "CONTCAR",
            "MACE-SiO2": RAW_DIR / "mlff_runs" / "MACE-SiO2" / "compendium_by_pressure" / p_label / topo / "optimized.cif",
            "MACE-m0": RAW_DIR / "mlff_runs" / "MACE-m0" / "compendium_by_pressure" / p_label / topo / "optimized.cif",
            "DeepMD": RAW_DIR / "mlff_runs" / "DeepMD" / "compendium_by_pressure" / p_label / topo / "optimized.cif",
        }
        for label, s_path in sources.items():
            if not s_path.exists():
                continue
            with tempfile.TemporaryDirectory(prefix="pb_") as tmp:
                tmp_path = Path(tmp)
                atoms = ase.io.read(str(s_path))
                xyz_path = tmp_path / "struct.xyz"
                ase.io.write(str(xyz_path), atoms, format="xyz")
                cellpar = atoms.get_cell().cellpar()
                (tmp_path / "input.dat").write_text(
                    "struct.xyz\n"
                    f"{cellpar[0]:.6f} {cellpar[1]:.6f} {cellpar[2]:.6f}\n"
                    f"{cellpar[3]:.6f} {cellpar[4]:.6f} {cellpar[5]:.6f}\n"
                )
                shutil.copy2(pb_defaults, tmp_path / "defaults.dat")
                shutil.copy2(pb_uff, tmp_path / "UFF.atoms")
                res = subprocess.run([str(pb_bin)], cwd=tmp_path, input="input.dat\n", text=True, capture_output=True)
                if res.returncode == 0 and (tmp_path / "summary.dat").exists():
                    for line in (tmp_path / "summary.dat").read_text().splitlines():
                        if "PLD" in line:
                            rec[f"{label}_Df_ang"] = float(line.split()[-1])
                        elif "LCD" in line:
                            rec[f"{label}_Di_ang"] = float(line.split()[-1])
                        elif "ASA_m2/g" in line:
                            rec[f"{label}_ASA_m2_g"] = float(line.split()[-1])
                        elif "V_g/cm3" in line or "PO_V_cm3/g" in line:
                            rec[f"{label}_V_PO_cm3_g"] = float(line.split()[-1])
        records.append(rec)

    pd.DataFrame(records).to_csv(out_tsv, sep="\t", index=False)
    print(f"Wrote {out_tsv} ({len(records)} rows)")


if __name__ == "__main__":
    main()
