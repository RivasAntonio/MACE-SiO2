#!/usr/bin/env python3
"""
Extract DFT reference data for JU-87 supercell across 5 hydrostatic pressures:
  - negat_00.40GPa (-0.40 GPa)
  - negat_00.20GPa (-0.20 GPa)
  - posit_00.00GPa ( 0.00 GPa)
  - posit_01.00GPa (+1.00 GPa)
  - posit_01.50GPa (+1.50 GPa)

Data source: Calculations/Tests/Test_10_JU87_3MR_Pressure/dft/<pressure>/SIMU_final/{CONTCAR, OUTCAR}
Performs ring analysis using ~/bin/ring_distorsion.py to establish 3MR baseline metrics.
"""

import sys
from pathlib import Path
import pandas as pd
from ase.io import read
import spglib

# Add ~/bin to sys.path for ring_distorsion.py
HOME = Path.home()
BIN_DIR = HOME / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

try:
    import ring_distorsion as rd
except ImportError:
    rd = None
    print("Warning: ring_distorsion module could not be imported from ~/bin.")

REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_DIR = Path(__file__).resolve().parent
JU_DIR = TEST_DIR / "dft"
OUT_DIR = TEST_DIR

PRESSURES = [
    ("negat_00.40GPa", -0.40),
    ("negat_00.20GPa", -0.20),
    ("posit_00.00GPa",  0.00),
    ("posit_01.00GPa",  1.00),
    ("posit_01.50GPa",  1.50),
]


def extract_dft():
    records = []
    print("=" * 80)
    print("Extracting DFT reference data for JU-87 supercell (204 atoms: 68 Si, 136 O)...")
    print("=" * 80)

    for p_label, p_val in PRESSURES:
        sim_dir = JU_DIR / p_label / "SIMU_final"
        contcar = sim_dir / "CONTCAR"
        outcar = sim_dir / "OUTCAR"

        if not contcar.exists() or not outcar.exists():
            print(f"Warning: {sim_dir} missing CONTCAR or OUTCAR, skipping.")
            continue

        atoms = read(str(contcar))
        n_atoms = len(atoms)
        vol = atoms.get_volume()
        a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
        fd_si = (68.0 / vol) * 1000.0  # Si atoms per 1000 A^3

        # Parse energy from OUTCAR
        e_tot = None
        with open(outcar, "r") as f:
            for line in f:
                if "energy  without entropy=" in line:
                    e_tot = float(line.split()[3])

        # Space group
        try:
            cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
            dataset = spglib.get_symmetry_dataset(cell, symprec=1e-2)
            intl = getattr(dataset, "international", "Unknown")
            num = getattr(dataset, "number", 0)
            sg_str = f"{intl} ({num})" if num > 0 else intl
        except Exception:
            sg_str = "Unknown"
            num = 0

        # Ring analysis for 3MR
        n_3mr = 0
        delta_3mr = None
        if rd is not None:
            try:
                res = rd.analyse_structure(str(contcar), lengths=[3], verbose=False)
                if 3 in res:
                    n_3mr = res[3].get("n_rings", 0)
                    delta_3mr = res[3].get("Delta", None)
            except Exception as e:
                print(f"Ring analysis error for {p_label}: {e}")

        records.append({
            "Model": "DFT",
            "Structure": "JU-87_supercell_112",
            "Pressure_Label": p_label,
            "Pressure_GPa": p_val,
            "Num_Atoms": n_atoms,
            "Total_Energy_eV": e_tot,
            "Energy_per_atom_eV": (e_tot / n_atoms) if e_tot is not None else None,
            "Volume_ang3": vol,
            "Volume_per_atom_ang3": vol / n_atoms,
            "FD_Si_T_per_1000ang3": fd_si,
            "a_ang": a,
            "b_ang": b,
            "c_ang": c,
            "alpha_deg": alpha,
            "beta_deg": beta,
            "gamma_deg": gamma,
            "Space_Group": sg_str,
            "Space_Group_Number": num,
            "Rings_3MR_count": n_3mr,
            "Delta_3MR_ang": delta_3mr,
        })
        print(f"  [{p_label}] P = {p_val:+.2f} GPa | V = {vol:.2f} A^3 ({vol/n_atoms:.3f} A^3/atom) | E/at = {e_tot/n_atoms:.4f} eV | 3MR: {n_3mr} (Delta={delta_3mr:.5f} A)")

    df = pd.DataFrame(records)
    out_tsv = OUT_DIR / "dft_reference_summary.tsv"
    df.to_csv(out_tsv, sep="\t", index=False)
    print(f"\nSaved DFT reference dataset to:\n  -> {out_tsv}")
    return df


if __name__ == "__main__":
    extract_dft()
