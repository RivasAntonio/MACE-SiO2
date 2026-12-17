#!/usr/bin/env python3
"""
Process Test 08 (AFI 0-5 GPa compression/decompression) and Test 12 (AFI 300 K MD).

Reads:
  - raw/dft/AFI/r2scan_pressure/posit_*GPa/{CONTCAR,OUTCAR}
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_08_AFI_Pressure/
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_12_AFI_MD/
  - raw/baselines/Test_12_AFI_MD/{lammps,mace-matpes-r2scan}/AFI/linear/
  - data/T08_T12_AFI/T08_experimental_AFI_compression.tsv (curated experimental ref)

Writes (to data/T08_T12_AFI/):
  - dft_afi_r2scan_pressure_summary.tsv
  - AFI_fire_rfo_summary_{MACE-SiO2,DeepMD,MACE-m0}.tsv
  - AFI_bfgs_rfo_summary_MACE-SiO2_fix_sym.tsv
  - T08_simulated_AFI_cell_parameters.tsv
  - T08_simulated_AFI_lowest_energy_trajectory.tsv
  - T08_AFI_bulk_modulus_summary.tsv
  - T08_AFI_bulk_modulus_BM2_Kprime4_summary.tsv
  - T08_AFI_bonds_and_angles_summary.tsv
  - T08_afi_siosi_histograms.npz
  - all_methods_angles.npz
"""

import shutil
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from ase.neighborlist import NeighborList
from scipy.optimize import curve_fit

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

try:
    import spglib
    HAS_SPGLIB = True
except ImportError:
    HAS_SPGLIB = False

MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]


def compute_geometry_stats(atoms, cutoff: float = 2.1):
    nl = NeighborList([cutoff / 2.0] * len(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    positions = atoms.get_positions()
    cell = atoms.get_cell()
    symbols = atoms.get_chemical_symbols()
    si_o_bonds, o_si_o_angles, si_o_si_angles = [], [], []
    for i, sym in enumerate(symbols):
        if sym == "Si":
            indices, offsets = nl.get_neighbors(i)
            o_nbrs = []
            for j, offset in zip(indices, offsets):
                if symbols[j] == "O":
                    pos_j = positions[j] + np.dot(offset, cell)
                    d = np.linalg.norm(positions[i] - pos_j)
                    if d < cutoff:
                        si_o_bonds.append(d)
                        o_nbrs.append(pos_j)
            for a in range(len(o_nbrs)):
                for b in range(a + 1, len(o_nbrs)):
                    v1 = o_nbrs[a] - positions[i]
                    v2 = o_nbrs[b] - positions[i]
                    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    o_si_o_angles.append(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        elif sym == "O":
            indices, offsets = nl.get_neighbors(i)
            si_nbrs = []
            for j, offset in zip(indices, offsets):
                if symbols[j] == "Si":
                    pos_j = positions[j] + np.dot(offset, cell)
                    if np.linalg.norm(positions[i] - pos_j) < cutoff:
                        si_nbrs.append(pos_j)
            if len(si_nbrs) == 2:
                v1 = si_nbrs[0] - positions[i]
                v2 = si_nbrs[1] - positions[i]
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                si_o_si_angles.append(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
    return np.array(si_o_bonds), np.array(o_si_o_angles), np.array(si_o_si_angles)


def bm2_p(v, v0, k0):
    eta = (v0 / v) ** (2.0 / 3.0)
    return 1.5 * k0 * (eta ** 3.5 - eta ** 2.5)


def bm3_p(v, v0, k0, kp):
    eta = (v0 / v) ** (2.0 / 3.0)
    return 1.5 * k0 * (eta ** 3.5 - eta ** 2.5) * (1.0 + 0.75 * (kp - 4.0) * (eta - 1.0))


def linear_p(v, v0, k0):
    return k0 * (1.0 - v / v0)


def get_sg(atoms) -> str:
    if not HAS_SPGLIB:
        return "Unknown"
    try:
        ds = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.get_atomic_numbers()),
            symprec=1e-2,
        )
        if ds is None:
            return "Unknown"
        num = int(getattr(ds, "number", 0))
        intl = getattr(ds, "international", "Unknown")
        return f"{intl} ({num})" if num > 0 else intl
    except Exception:
        return "Unknown"


def extract_dft_afi(out_dir: Path) -> pd.DataFrame:
    dft_dir = RAW_DIR / "dft" / "AFI" / "r2scan_pressure"
    p_folders = sorted(dft_dir.glob("posit_*GPa"))
    rows = []
    for pf in p_folders:
        p_gpa = float(pf.name.replace("posit_", "").replace("GPa", ""))
        contcar = pf / "SIMU_final" / "CONTCAR"
        outcar = pf / "SIMU_final" / "OUTCAR"
        if not contcar.exists():
            contcar = pf / "CONTCAR"
        if not outcar.exists():
            outcar = pf / "OUTCAR"
        if not contcar.exists() or not outcar.exists():
            continue
        atoms = ase.io.read(str(contcar))
        n_at = len(atoms)
        vol_sup = float(atoms.get_volume())
        vol_unit = vol_sup / 2.0
        a_s, b_s, c_s, alpha, beta, gamma = [float(x) for x in atoms.get_cell().cellpar()]
        c_u = c_s / 2.0
        e_tot = np.nan
        fmax = np.nan
        try:
            at_out = ase.io.read(str(outcar), format="vasp-out", index=-1)
            e_tot = float(at_out.get_potential_energy())
            fmax = float(np.max(np.linalg.norm(at_out.get_forces(), axis=1)))
        except Exception:
            with open(outcar, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "free  energy   TOTEN" in line:
                        e_tot = float(line.split()[4])
        sio, osio, siosi = compute_geometry_stats(atoms)
        rows.append(
            {
                "Pressure_Label": pf.name,
                "Pressure_GPa": p_gpa,
                "Model": "DFT",
                "Protocol": "r2scan_rvv10",
                "Direction": "compression",
                "Num_Atoms": n_at,
                "Volume_unit_A3": vol_unit,
                "Volume_sup_A3": vol_sup,
                "a_unit": a_s,
                "b_unit": b_s,
                "c_unit": c_u,
                "a_sup": a_s,
                "b_sup": b_s,
                "c_sup": c_s,
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "Energy_total_eV": e_tot,
                "Energy_unit_eV": e_tot / 2.0,
                "Energy_per_atom_eV": e_tot / n_at,
                "SpaceGroup_symprec_1e-2": get_sg(atoms),
                "fmax_eV_A": fmax,
                "Si_O_mean": float(np.mean(sio)),
                "Si_O_std": float(np.std(sio)),
                "Si_O_min": float(np.min(sio)),
                "Si_O_max": float(np.max(sio)),
                "O_Si_O_mean": float(np.mean(osio)),
                "O_Si_O_std": float(np.std(osio)),
                "Si_O_Si_mean": float(np.mean(siosi)),
                "Si_O_Si_std": float(np.std(siosi)),
                "Si_O_Si_min": float(np.min(siosi)),
                "Si_O_Si_max": float(np.max(siosi)),
            }
        )
    df = pd.DataFrame(rows).sort_values("Pressure_GPa").reset_index(drop=True)
    e0 = float(df.loc[df["Pressure_GPa"] == 0.0, "Energy_per_atom_eV"].iloc[0])
    v0 = float(df.loc[df["Pressure_GPa"] == 0.0, "Volume_unit_A3"].iloc[0])
    df["Delta_E_per_atom_meV"] = (df["Energy_per_atom_eV"] - e0) * 1000.0
    df["V_over_V0"] = df["Volume_unit_A3"] / v0
    df.to_csv(out_dir / "dft_afi_r2scan_pressure_summary.tsv", sep="\t", index=False)
    print(f"Wrote dft_afi_r2scan_pressure_summary.tsv ({len(df)} rows)")
    return df


def process_t08_mlff_and_eos(df_dft: pd.DataFrame, out_dir: Path):
    fix_sym_src = RAW_DIR / "mlff_runs" / "MACE-SiO2" / "Test_08_AFI_Pressure" / "outputs_bfgs_rfo_fix_symmetry" / "AFI_bfgs_rfo_summary.tsv"
    if fix_sym_src.exists():
        shutil.copy2(fix_sym_src, out_dir / "AFI_bfgs_rfo_summary_MACE-SiO2_fix_sym.tsv")

    cell_frames = []
    min_frames = []
    eos_rows = []
    bm2_rows = []

    exp_path = out_dir / "T08_experimental_AFI_compression.tsv"
    if exp_path.exists():
        df_exp = pd.read_csv(exp_path, sep="\t").dropna(subset=["Pressure_GPa"])
        v_exp = df_exp["V_ang3"].to_numpy()
        p_exp = df_exp["Pressure_GPa"].to_numpy()
        popt2, pcov2 = curve_fit(bm2_p, v_exp, p_exp, p0=[v_exp[0], 25.0], maxfev=10000)
        perr2 = np.sqrt(np.diag(pcov2))
        pred2 = bm2_p(v_exp, *popt2)
        ss_tot = np.sum((p_exp - p_exp.mean()) ** 2)
        bm2_rows.append(
            {
                "System/Model": "Experiment (XRD)",
                "Protocol / Trajectory": "Hydrostatic Compression (Haines et al.)",
                "V0_ang3": float(popt2[0]),
                "V0_err": float(perr2[0]),
                "K0_GPa": float(popt2[1]),
                "K0_err": float(perr2[1]),
                "K0_prime": 4.0,
                "R2": float(1.0 - np.sum((p_exp - pred2) ** 2) / ss_tot),
                "RMSE_GPa": float(np.sqrt(np.mean((p_exp - pred2) ** 2))),
            }
        )
        eos_rows.append(
            {
                "Model": "Experiment (XRD)",
                "V0_ang3": float(popt2[0]),
                "K0_BM2_GPa": float(popt2[1]),
                "K0_BM2_err_GPa": float(perr2[1]),
                "R2_BM2": float(1.0 - np.sum((p_exp - pred2) ** 2) / ss_tot),
            }
        )

    for model in MODELS:
        src = RAW_DIR / "mlff_runs" / model / "Test_08_AFI_Pressure" / "outputs_fire_rfo" / "AFI_fire_rfo_summary.tsv"
        dst = out_dir / f"AFI_fire_rfo_summary_{model}.tsv"
        shutil.copy2(src, dst)
        df_m = pd.read_csv(src, sep="\t")
        v0_m = float(df_m.loc[(df_m["Direction"] == "compression") & (df_m["Pressure_GPa"] == 0.0), "Volume_ang3"].iloc[0])
        e0_m = float(df_m.loc[(df_m["Direction"] == "compression") & (df_m["Pressure_GPa"] == 0.0), "Energy_per_atom_eV"].iloc[0])
        df_m["V_over_V0"] = df_m["Volume_ang3"] / v0_m
        df_m["Delta_E_per_atom_meV"] = (df_m["Energy_per_atom_eV"] - e0_m) * 1000.0
        df_m["Model"] = model
        cell_frames.append(df_m)

        min_rows = [df_m[df_m["Pressure_GPa"] == p].loc[df_m[df_m["Pressure_GPa"] == p]["Energy_eV"].idxmin()].copy() for p in sorted(df_m["Pressure_GPa"].unique())]
        df_min = pd.DataFrame(min_rows)
        min_frames.append(df_min)

        v_m = df_min["Volume_ang3"].to_numpy()
        p_m = df_min["Pressure_GPa"].to_numpy()
        popt2, pcov2 = curve_fit(bm2_p, v_m, p_m, p0=[v_m[0], 20.0], maxfev=10000)
        perr2 = np.sqrt(np.diag(pcov2))
        pred2 = bm2_p(v_m, *popt2)
        ss_tot = np.sum((p_m - p_m.mean()) ** 2)
        r2_2 = float(1.0 - np.sum((p_m - pred2) ** 2) / ss_tot)
        bm2_rows.append(
            {
                "System/Model": model,
                "Protocol / Trajectory": "FIRE+RFO (No Sym, Lowest-Energy Ground State)",
                "V0_ang3": float(popt2[0]),
                "V0_err": float(perr2[0]),
                "K0_GPa": float(popt2[1]),
                "K0_err": float(perr2[1]),
                "K0_prime": 4.0,
                "R2": r2_2,
                "RMSE_GPa": float(np.sqrt(np.mean((p_m - pred2) ** 2))),
            }
        )
        popt_lin, pcov_lin = curve_fit(linear_p, v_m, p_m, p0=[v_m[0], 20.0], maxfev=10000)
        eos_rows.append(
            {
                "Model": model,
                "V0_ang3": float(popt2[0]),
                "K0_BM2_GPa": float(popt2[1]),
                "K0_BM2_err_GPa": float(perr2[1]),
                "R2_BM2": r2_2,
                "K0_Linear_GPa": float(popt_lin[1]),
            }
        )

    v_d = df_dft["Volume_unit_A3"].to_numpy()
    p_d = df_dft["Pressure_GPa"].to_numpy()
    popt2_d, pcov2_d = curve_fit(bm2_p, v_d, p_d, p0=[v_d[0], 25.0], maxfev=10000)
    perr2_d = np.sqrt(np.diag(pcov2_d))
    pred2_d = bm2_p(v_d, *popt2_d)
    ss_tot_d = np.sum((p_d - p_d.mean()) ** 2)
    r2_2d = float(1.0 - np.sum((p_d - pred2_d) ** 2) / ss_tot_d)
    bm2_rows.append(
        {
            "System/Model": "DFT (r2SCAN+rVV10)",
            "Protocol / Trajectory": "VASP r2SCAN+rVV10 (0-5 GPa)",
            "V0_ang3": float(popt2_d[0]),
            "V0_err": float(perr2_d[0]),
            "K0_GPa": float(popt2_d[1]),
            "K0_err": float(perr2_d[1]),
            "K0_prime": 4.0,
            "R2": r2_2d,
            "RMSE_GPa": float(np.sqrt(np.mean((p_d - pred2_d) ** 2))),
        }
    )
    eos_rows.append(
        {
            "Model": "DFT",
            "V0_ang3": float(popt2_d[0]),
            "K0_BM2_GPa": float(popt2_d[1]),
            "K0_BM2_err_GPa": float(perr2_d[1]),
            "R2_BM2": r2_2d,
        }
    )

    df_dft_copy = pd.DataFrame(
        [
            {
                "Direction": "compression",
                "Pressure_GPa": r["Pressure_GPa"],
                "Energy_eV": r["Energy_total_eV"],
                "Energy_per_atom_eV": r["Energy_per_atom_eV"],
                "Volume_ang3": r["Volume_unit_A3"],
                "a_ang": r["a_unit"],
                "b_ang": r["b_unit"],
                "c_ang": r["c_unit"],
                "alpha_deg": r["alpha"],
                "beta_deg": r["beta"],
                "gamma_deg": r["gamma"],
                "c_over_a": r["c_unit"] / r["a_unit"],
                "V_over_V0": r["V_over_V0"],
                "Delta_E_per_atom_meV": r["Delta_E_per_atom_meV"],
                "Model": "DFT",
            }
            for _, r in df_dft.iterrows()
        ]
    )

    pd.concat(cell_frames, ignore_index=True).to_csv(out_dir / "T08_simulated_AFI_cell_parameters.tsv", sep="\t", index=False)
    pd.concat(min_frames + [df_dft_copy], ignore_index=True).to_csv(
        out_dir / "T08_simulated_AFI_lowest_energy_trajectory.tsv", sep="\t", index=False
    )
    pd.DataFrame(eos_rows).to_csv(out_dir / "T08_AFI_bulk_modulus_summary.tsv", sep="\t", index=False)
    pd.DataFrame(bm2_rows).to_csv(out_dir / "T08_AFI_bulk_modulus_BM2_Kprime4_summary.tsv", sep="\t", index=False)
    print("Wrote T08 cell parameters, lowest energy trajectory, and bulk modulus summaries")


def extract_bonds_angles_and_histograms(df_dft: pd.DataFrame, out_dir: Path):
    rows = []
    for _, r in df_dft.iterrows():
        rows.append(
            {
                "Model": "DFT",
                "Protocol": "r2SCAN+rVV10",
                "Direction": "compression",
                "Pressure_GPa": r["Pressure_GPa"],
                "Si_O_mean": r["Si_O_mean"],
                "Si_O_std": r["Si_O_std"],
                "Si_O_min": r["Si_O_min"],
                "Si_O_max": r["Si_O_max"],
                "O_Si_O_mean": r["O_Si_O_mean"],
                "O_Si_O_std": r["O_Si_O_std"],
                "Si_O_Si_mean": r["Si_O_Si_mean"],
                "Si_O_Si_std": r["Si_O_Si_std"],
                "Si_O_Si_min": r["Si_O_Si_min"],
                "Si_O_Si_max": r["Si_O_Si_max"],
            }
        )
    hist_npz = {}
    for model in MODELS:
        base_dir = RAW_DIR / "mlff_runs" / model / "Test_08_AFI_Pressure" / "outputs_fire_rfo"
        for direction in ["compression", "decompression"]:
            dir_path = base_dir / direction
            if not dir_path.exists():
                continue
            for f in sorted(dir_path.glob("optimized_*GPa.cif")):
                p_val = float(f.name.replace("optimized_", "").replace("GPa.cif", ""))
                at = ase.io.read(str(f))
                sio, osio, siosi = compute_geometry_stats(at)
                rows.append(
                    {
                        "Model": model,
                        "Protocol": "No Symmetry",
                        "Direction": direction,
                        "Pressure_GPa": p_val,
                        "Si_O_mean": float(np.mean(sio)),
                        "Si_O_std": float(np.std(sio)),
                        "Si_O_min": float(np.min(sio)),
                        "Si_O_max": float(np.max(sio)),
                        "O_Si_O_mean": float(np.mean(osio)),
                        "O_Si_O_std": float(np.std(osio)),
                        "Si_O_Si_mean": float(np.mean(siosi)),
                        "Si_O_Si_std": float(np.std(siosi)),
                        "Si_O_Si_min": float(np.min(siosi)),
                        "Si_O_Si_max": float(np.max(siosi)),
                    }
                )
                if (direction == "compression" and p_val in (0.0, 5.0)) or (direction == "decompression" and p_val == 0.0):
                    hist_npz[f"{model}__{direction}__{p_val:.1f}"] = siosi

    dft_dir = RAW_DIR / "dft" / "AFI" / "r2scan_pressure"
    for p_val, p_label in [(0.0, "posit_00.00GPa"), (5.0, "posit_05.00GPa")]:
        c_path = dft_dir / p_label / "SIMU_final" / "CONTCAR"
        if not c_path.exists():
            c_path = dft_dir / p_label / "CONTCAR"
        if c_path.exists():
            _, _, siosi = compute_geometry_stats(ase.io.read(str(c_path)))
            hist_npz[f"DFT__{p_val:.1f}"] = siosi

    pd.DataFrame(rows).sort_values(["Model", "Direction", "Pressure_GPa"]).to_csv(
        out_dir / "T08_AFI_bonds_and_angles_summary.tsv", sep="\t", index=False
    )
    np.savez(out_dir / "T08_afi_siosi_histograms.npz", **hist_npz)
    print(f"Wrote T08_AFI_bonds_and_angles_summary.tsv ({len(rows)} rows) & T08_afi_siosi_histograms.npz ({len(hist_npz)} keys)")


def extract_t12_md_angles(out_dir: Path):
    mace_ft_opt = RAW_DIR / "mlff_runs" / "MACE-SiO2" / "Test_12_AFI_MD" / "outputs_optimization" / "optimization.traj"
    ref_atoms = ase.io.read(str(mace_ft_opt), index=0)
    o_indices = [i for i, s in enumerate(ref_atoms.get_chemical_symbols()) if s == "O"]
    si_indices = set(i for i, s in enumerate(ref_atoms.get_chemical_symbols()) if s == "Si")

    nl = NeighborList([1.0] * len(ref_atoms), self_interaction=False, bothways=True)
    nl.update(ref_atoms)
    triplets = []
    for o_idx in o_indices:
        si_nbrs = [n for n in nl.get_neighbors(o_idx)[0] if n in si_indices]
        if len(si_nbrs) == 2:
            v1 = ref_atoms.get_distance(o_idx, si_nbrs[0], mic=True, vector=True)
            v2 = ref_atoms.get_distance(o_idx, si_nbrs[1], mic=True, vector=True)
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            ang = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            if np.isclose(ang, 180.0, atol=1e-4):
                triplets.append((si_nbrs[0], o_idx, si_nbrs[1]))

    methods_cfg = {
        "DeepMD": {
            "dir": RAW_DIR / "mlff_runs" / "DeepMD" / "Test_12_AFI_MD",
            "opt": "outputs_optimization/optimization.traj",
            "equil": "outputs_md/equil_npt300K.traj",
            "prod": "outputs_md/prod_nvt300K.traj",
            "fmt": "traj",
            "stride": "100::10",
        },
        "MACE-PBE": {
            "dir": RAW_DIR / "mlff_runs" / "MACE-m0" / "Test_12_AFI_MD",
            "opt": "outputs_optimization/optimization.traj",
            "equil": "outputs_md/equil_npt300K.traj",
            "prod": "outputs_md/prod_nvt300K.traj",
            "fmt": "traj",
            "stride": "100::10",
        },
        "MACE-r2SCAN": {
            "dir": RAW_DIR / "baselines" / "Test_12_AFI_MD" / "mace-matpes-r2scan" / "AFI" / "linear",
            "opt": "outputs_optimization/optimization.traj",
            "equil": "outputs_md/equil_npt300K.traj",
            "prod": "outputs_md/prod_nvt300K.traj",
            "fmt": "traj",
            "stride": "10::1",
        },
        "SLC-FF": {
            "dir": RAW_DIR / "baselines" / "Test_12_AFI_MD" / "lammps" / "AFI" / "linear",
            "opt": "outputs_optimization/optimization.lammpstrj",
            "equil": "outputs_md/equilibration_npt.lammpstrj",
            "prod": "outputs_md/production_nvt.lammpstrj",
            "fmt": "lammps-dump-text",
            "stride": "20::40",
        },
        "MACE-FT": {
            "dir": RAW_DIR / "mlff_runs" / "MACE-SiO2" / "Test_12_AFI_MD",
            "opt": "outputs_optimization/optimization.traj",
            "equil": "outputs_md/equil_npt300K.traj",
            "prod": "outputs_md/prod_nvt300K.traj",
            "fmt": "traj",
            "stride": "100::10",
        },
    }

    all_angles = {}
    for m_name, cfg in methods_cfg.items():
        all_angles[m_name] = {}
        for phase in ["opt", "equil", "prod"]:
            fpath = cfg["dir"] / cfg[phase]
            idx_slice = ":" if phase == "opt" else cfg["stride"]
            frames = ase.io.read(str(fpath), index=idx_slice) if cfg["fmt"] == "traj" else ase.io.read(str(fpath), index=idx_slice, format=cfg["fmt"])
            angs = np.zeros((len(frames), len(triplets)))
            for f_i, fr in enumerate(frames):
                for t_i, (s1, o_i, s2) in enumerate(triplets):
                    v1 = fr.get_distance(o_i, s1, mic=True, vector=True)
                    v2 = fr.get_distance(o_i, s2, mic=True, vector=True)
                    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    angs[f_i, t_i] = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            all_angles[m_name][phase] = angs

    np.savez(out_dir / "all_methods_angles.npz", all_angles=all_angles)
    print(f"Wrote all_methods_angles.npz ({len(all_angles)} methods)")


def main():
    out_dir = DATA_DIR / "T08_T12_AFI"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_dft = extract_dft_afi(out_dir)
    process_t08_mlff_and_eos(df_dft, out_dir)
    extract_bonds_angles_and_histograms(df_dft, out_dir)
    extract_t12_md_angles(out_dir)


if __name__ == "__main__":
    main()
