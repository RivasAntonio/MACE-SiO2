#!/usr/bin/env python3
"""
Process Test 06 Extra-Large Pore SBU stability (D4R and T4R) and strain-scale descriptors.

Reads:
  - raw/mlff_runs/{MACE-SiO2,DeepMD,MACE-m0}/Test_06_Extra_Large_Pore/{AST,BEC,LTA}_{D4R,T4R}/
  - raw/baselines/structures/{FAU_dft_frame0.xyz,ZEO-5_dft_frame0.xyz}

Writes (to data/T06_extra_large_pore/):
  - T06_D4R_preservation_summary.tsv
  - T06_D4R_trajectories.tsv
  - T06_D4R_T4R_preservation_summary.tsv
  - T06_D4R_T4R_trajectories.tsv
  - T06_stability.tsv
  - T06_T4R_distributions_and_volume.npz
  - T06_SBU_strain_scale_4MR_T4R.npz
"""

import sys
from collections import defaultdict
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from ase.neighborlist import NeighborList
from scipy.spatial import cKDTree

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, RAW_DIR

_PROC_DIR = Path(__file__).resolve().parent
if str(_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(_PROC_DIR))
import ring_distorsion as rd

MODELS = ["MACE-SiO2", "DeepMD", "MACE-m0"]
TEMPS = [10, 300, 800]


def compute_cavity_diameter(atoms, probe_step: float = 0.45, r_O: float = 1.35) -> float:
    cell = np.array(atoms.get_cell())
    syms = atoms.get_chemical_symbols()
    pos_o = atoms.positions[[i for i, s in enumerate(syms) if s == "O"]]
    inv_cell = np.linalg.inv(cell)
    o_frac = pos_o @ inv_cell
    shifts = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)])
    all_o_cart = (o_frac[:, None, :] + shifts[None, :, :]).reshape(-1, 3) @ cell
    kdtree = cKDTree(all_o_cart)
    lengths = atoms.get_cell().lengths()
    gx = np.linspace(0, 1, max(8, int(np.ceil(lengths[0] / probe_step))), endpoint=False)
    gy = np.linspace(0, 1, max(8, int(np.ceil(lengths[1] / probe_step))), endpoint=False)
    gz = np.linspace(0, 1, max(8, int(np.ceil(lengths[2] / probe_step))), endpoint=False)
    grid_cart = np.array(np.meshgrid(gx, gy, gz)).T.reshape(-1, 3) @ cell
    dists, _ = kdtree.query(grid_cart)
    return float(2.0 * np.max(np.maximum(0.0, dists - r_O)))


def extract_d4r_and_t4r(atoms, cutoff: float = 2.15):
    chem_syms = atoms.get_chemical_symbols()
    t_indices = [i for i, sym in enumerate(chem_syms) if sym != "O"]
    pos_t = atoms.positions[t_indices]
    pos_o = atoms.positions[[i for i, sym in enumerate(chem_syms) if sym == "O"]]
    cell = np.array(atoms.get_cell())
    adj, _ = rd.build_graph(pos_t, pos_o, cell, atoms_obj=atoms, cutoff=cutoff)
    dist = rd.bfs_distances(adj, len(pos_t))
    four_rings = rd.find_rings_of_length(adj, 4, dist)
    four_ring_sets = [frozenset(r) for r in four_rings]

    n_four = len(four_ring_sets)
    ring_adj = defaultdict(set)
    for i in range(n_four):
        for j in range(i + 1, n_four):
            if len(four_ring_sets[i] & four_ring_sets[j]) == 2:
                ring_adj[i].add(j)
                ring_adj[j].add(i)

    d4r_count = 0
    for i in range(n_four):
        r1 = four_ring_sets[i]
        for j in range(i + 1, n_four):
            r2 = four_ring_sets[j]
            if not r1.isdisjoint(r2):
                continue
            shared_nbrs = ring_adj[i] & ring_adj[j]
            if len(shared_nbrs) == 4 and (r1 | r2) == set().union(*(four_ring_sets[k] for k in shared_nbrs)):
                d4r_count += 1

    t4r_count = 0
    for i in range(n_four):
        r1 = four_ring_sets[i]
        for j in range(i + 1, n_four):
            r2 = four_ring_sets[j]
            if not r1.isdisjoint(r2):
                continue
            for k in range(j + 1, n_four):
                r3 = four_ring_sets[k]
                if not r1.isdisjoint(r3) or not r2.isdisjoint(r3):
                    continue
                if len(ring_adj[i] & ring_adj[j]) == 2 and len(ring_adj[j] & ring_adj[k]) == 2 and len(ring_adj[i] & ring_adj[k]) == 2:
                    t4r_count += 1

    return n_four, d4r_count, t4r_count, adj, dist


def get_sio_and_siosi(atoms, cutoff_sio: float = 2.1):
    nl = NeighborList([cutoff_sio / 2.0] * len(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    positions = atoms.get_positions()
    cell = atoms.get_cell()
    symbols = atoms.get_chemical_symbols()
    sio_dists = []
    siosi_angs = []
    for i, sym in enumerate(symbols):
        if sym == "Si":
            indices, offsets = nl.get_neighbors(i)
            for j, offset in zip(indices, offsets):
                if symbols[j] == "O":
                    d = np.linalg.norm(positions[i] - (positions[j] + np.dot(offset, cell)))
                    if d < cutoff_sio:
                        sio_dists.append(d)
        elif sym == "O":
            indices, offsets = nl.get_neighbors(i)
            si_nbrs = []
            for j, offset in zip(indices, offsets):
                if symbols[j] == "Si":
                    pos_j = positions[j] + np.dot(offset, cell)
                    if np.linalg.norm(positions[i] - pos_j) < cutoff_sio:
                        si_nbrs.append(pos_j)
            if len(si_nbrs) == 2:
                v1 = si_nbrs[0] - positions[i]
                v2 = si_nbrs[1] - positions[i]
                cos_ang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                siosi_angs.append(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
    return np.array(sio_dists), np.array(siosi_angs)


def get_siosi_and_sisi(atoms, cutoff_sio: float = 2.1, cutoff_sisi: float = 3.8):
    _, siosi_angs = get_sio_and_siosi(atoms, cutoff_sio)
    nl_sisi = NeighborList([cutoff_sisi / 2.0] * len(atoms), self_interaction=False, bothways=True)
    nl_sisi.update(atoms)
    positions = atoms.get_positions()
    cell = atoms.get_cell()
    symbols = atoms.get_chemical_symbols()
    sisi_dists = []
    for i, sym in enumerate(symbols):
        if sym == "Si":
            indices, offsets = nl_sisi.get_neighbors(i)
            for j, offset in zip(indices, offsets):
                if symbols[j] == "Si" and j > i:
                    d = np.linalg.norm(positions[i] - (positions[j] + np.dot(offset, cell)))
                    if 2.5 <= d <= 3.6:
                        sisi_dists.append(d)
    return siosi_angs, np.array(sisi_dists)


def process_sbu_series(systems, out_summary: Path, out_traj: Path, is_d4r_only: bool):
    sum_rows = []
    traj_rows = []
    for struct_name in systems:
        ref_cif = None
        for m in MODELS:
            c = RAW_DIR / "mlff_runs" / m / "Test_06_Extra_Large_Pore" / struct_name / f"{struct_name}.cif"
            if c.exists():
                ref_cif = c
                break
        if ref_cif is None:
            continue
        at_ref = ase.io.read(str(ref_cif))
        v_ref = float(at_ref.get_volume())
        n_si_ref = sum(1 for s in at_ref.get_chemical_symbols() if s != "O")
        fd_ref = (n_si_ref / v_ref) * 1000.0
        dc_ref = compute_cavity_diameter(at_ref)
        n4_ref, nd4r_ref, nt4r_ref, adj_ref, dist_ref = extract_d4r_and_t4r(at_ref)
        rmax_ref = 0
        for L in (12, 10, 8, 6, 4):
            if rd.find_rings_of_length(adj_ref, L, dist_ref):
                rmax_ref = L
                break

        base_ref = {
            "Structure": struct_name,
            "Model": "Reference",
            "State": "CIF_Reference",
            "Temperature": "0 K",
            "Volume_A3": v_ref,
        }
        if is_d4r_only:
            base_ref["Volume_Change_pct"] = 0.0
        base_ref.update(
            {
                "FD_T_per_1000A3": fd_ref,
                "D_cavity_A": dc_ref,
                "Max_Ring_MR": rmax_ref,
                "N_4MR": float(n4_ref),
                "N_D4R": float(nd4r_ref),
            }
        )
        if not is_d4r_only:
            base_ref["N_T4R"] = float(nt4r_ref)
        base_ref["Preservation_D4R_pct"] = 100.0
        if not is_d4r_only:
            base_ref["Preservation_T4R_pct"] = 100.0
        base_ref["Preservation_Status"] = "Ideal Reference (100%)"
        if is_d4r_only:
            base_ref["Collapse_Time_ps"] = np.nan
        sum_rows.append(base_ref)

        for model in MODELS:
            s_dir = RAW_DIR / "mlff_runs" / model / "Test_06_Extra_Large_Pore" / struct_name
            if not s_dir.exists():
                continue
            opt_cif = s_dir / "outputs_optimization" / "optimized.cif"
            if opt_cif.exists():
                at_opt = ase.io.read(str(opt_cif))
                v_opt = float(at_opt.get_volume())
                n4, nd4r, nt4r, _, _ = extract_d4r_and_t4r(at_opt)
                p_d4r = 100.0 * nd4r / nd4r_ref if nd4r_ref > 0 else 0.0
                p_t4r = 100.0 * nt4r / nt4r_ref if nt4r_ref > 0 else 0.0
                row_opt = {
                    "Structure": struct_name,
                    "Model": model,
                    "State": "0K_Opt",
                    "Temperature": "0 K",
                    "Volume_A3": v_opt,
                }
                if is_d4r_only:
                    row_opt["Volume_Change_pct"] = (v_opt - v_ref) / v_ref * 100.0
                row_opt.update(
                    {
                        "FD_T_per_1000A3": (n_si_ref / v_opt) * 1000.0,
                        "D_cavity_A": compute_cavity_diameter(at_opt),
                        "Max_Ring_MR": rmax_ref,
                        "N_4MR": float(n4),
                        "N_D4R": float(nd4r),
                    }
                )
                if not is_d4r_only:
                    row_opt["N_T4R"] = float(nt4r)
                row_opt["Preservation_D4R_pct"] = p_d4r
                if not is_d4r_only:
                    row_opt["Preservation_T4R_pct"] = p_t4r
                row_opt["Preservation_Status"] = "Fully Preserved" if (p_d4r >= 99.0 if is_d4r_only else p_t4r >= 99.0) else "Partially Preserved"
                if is_d4r_only:
                    row_opt["Collapse_Time_ps"] = np.nan
                sum_rows.append(row_opt)

            for temp in TEMPS:
                traj_p = s_dir / "outputs_stability" / f"npt_{temp}K.traj"
                if not traj_p.exists():
                    continue
                frames = ase.io.read(str(traj_p), index=":")
                sample_idxs = sorted(set(np.linspace(0, len(frames) - 1, min(11, len(frames)), dtype=int)))
                p_d4r_list, p_t4r_list = [], []
                for f_idx in sample_idxs:
                    at = frames[f_idx]
                    v = float(at.get_volume())
                    n4, nd4r, nt4r, _, _ = extract_d4r_and_t4r(at)
                    p_d4r = 100.0 * nd4r / nd4r_ref if nd4r_ref > 0 else 0.0
                    p_t4r = 100.0 * nt4r / nt4r_ref if nt4r_ref > 0 else 0.0
                    p_d4r_list.append(p_d4r)
                    p_t4r_list.append(p_t4r)
                    t_rec = {
                        "Structure": struct_name,
                        "Model": model,
                        "Temperature": f"{temp}K",
                        "Frame_Index": int(f_idx),
                    }
                    if is_d4r_only:
                        t_rec["Time_ps"] = float(f_idx * 0.05)
                    t_rec["Volume_A3"] = v
                    if is_d4r_only:
                        t_rec["Volume_Change_pct"] = (v - v_ref) / v_ref * 100.0
                    t_rec.update(
                        {
                            "FD_T_per_1000A3": (n_si_ref / v) * 1000.0,
                            "D_cavity_A": compute_cavity_diameter(at),
                            "N_4MR": int(n4),
                            "N_D4R": int(nd4r),
                        }
                    )
                    if not is_d4r_only:
                        t_rec["N_T4R"] = int(nt4r)
                        t_rec["Preservation_T4R_pct"] = p_t4r
                    else:
                        t_rec["Preservation_D4R_pct"] = p_d4r
                    traj_rows.append(t_rec)

                final_d4r = p_d4r_list[-1]
                final_t4r = p_t4r_list[-1]
                key_p = final_d4r if is_d4r_only else final_t4r
                status = "Fully Preserved" if key_p >= 95.0 else ("Partially Preserved" if key_p >= 50.0 else "Collapsed")
                s_rec = {
                    "Structure": struct_name,
                    "Model": model,
                    "State": f"NPT_{temp}K_Final",
                    "Temperature": f"{temp} K",
                    "Volume_A3": float(frames[-1].get_volume()),
                }
                if is_d4r_only:
                    s_rec["Volume_Change_pct"] = (float(frames[-1].get_volume()) - v_ref) / v_ref * 100.0
                s_rec.update(
                    {
                        "FD_T_per_1000A3": (n_si_ref / float(frames[-1].get_volume())) * 1000.0,
                        "D_cavity_A": compute_cavity_diameter(frames[-1]),
                        "Max_Ring_MR": rmax_ref,
                        "N_4MR": float(n4),
                        "N_D4R": float(nd4r),
                    }
                )
                if not is_d4r_only:
                    s_rec["N_T4R"] = float(nt4r)
                s_rec["Preservation_D4R_pct"] = final_d4r
                if not is_d4r_only:
                    s_rec["Preservation_T4R_pct"] = final_t4r
                s_rec["Preservation_Status"] = status
                if is_d4r_only:
                    s_rec["Collapse_Time_ps"] = np.nan
                sum_rows.append(s_rec)

    pd.DataFrame(sum_rows).to_csv(out_summary, sep="\t", index=False)
    pd.DataFrame(traj_rows).to_csv(out_traj, sep="\t", index=False)
    print(f"Wrote {out_summary.name} ({len(sum_rows)} rows) & {out_traj.name} ({len(traj_rows)} rows)")


def build_t4r_npz_and_stability(out_dir: Path):
    stab_rows = []
    for sys_name in ["AST_T4R", "BEC_T4R", "LTA_T4R"]:
        for model in MODELS:
            stab_dir = RAW_DIR / "mlff_runs" / model / "Test_06_Extra_Large_Pore" / sys_name / "outputs_stability"
            if not stab_dir.exists():
                continue
            for temp in TEMPS:
                traj_p = stab_dir / f"npt_{temp}K.traj"
                if not traj_p.exists():
                    continue
                frames = ase.io.read(str(traj_p), index="::10")
                for idx, at in enumerate(frames):
                    stab_rows.append(
                        {
                            "System": sys_name,
                            "Model": model,
                            "Temperature": temp,
                            "Time": float(idx * 0.5),
                            "Volume": float(at.get_volume()),
                        }
                    )
    pd.DataFrame(stab_rows).to_csv(out_dir / "T06_stability.tsv", sep="\t", index=False)
    print(f"Wrote T06_stability.tsv ({len(stab_rows)} rows)")

    npz_data = {}
    for fw in ["AST", "BEC", "LTA"]:
        fw_dir = None
        for m in MODELS:
            cand = RAW_DIR / "mlff_runs" / m / "Test_06_Extra_Large_Pore" / f"{fw}_T4R"
            if (cand / "outputs_stability" / "npt_10K.traj").exists():
                fw_dir = cand
                break
        if fw_dir is None:
            continue
        opt_cif = fw_dir / "outputs_optimization" / "optimized.cif"
        if opt_cif.exists():
            sio, siosi = get_sio_and_siosi(ase.io.read(str(opt_cif)))
            npz_data[f"{fw}_opt_SiO"] = sio
            npz_data[f"{fw}_opt_SiOSi"] = siosi

        for temp in TEMPS:
            traj_p = fw_dir / "outputs_stability" / f"npt_{temp}K.traj"
            if not traj_p.exists():
                continue
            frames = ase.io.read(str(traj_p), index="5:")
            npz_data[f"{fw}_vol_{temp}K"] = np.array([a.get_volume() for a in frames])
            stride = max(1, len(frames) // 100)
            sio_all, siosi_all = [], []
            for a in frames[::stride]:
                d, ang = get_sio_and_siosi(a)
                sio_all.append(d)
                siosi_all.append(ang)
            npz_data[f"{fw}_{temp}K_SiO"] = np.concatenate(sio_all)
            npz_data[f"{fw}_{temp}K_SiOSi"] = np.concatenate(siosi_all)

    np.savez(out_dir / "T06_T4R_distributions_and_volume.npz", **npz_data)
    print(f"Wrote T06_T4R_distributions_and_volume.npz ({len(npz_data)} arrays)")


def build_strain_scale_npz(out_dir: Path):
    fau_xyz = RAW_DIR / "baselines" / "structures" / "FAU_dft_frame0.xyz"
    zeo5_xyz = RAW_DIR / "baselines" / "structures" / "ZEO-5_dft_frame0.xyz"
    fau_angles, fau_sisi = get_siosi_and_sisi(ase.io.read(str(fau_xyz)))
    zeo5_angles, zeo5_sisi = get_siosi_and_sisi(ase.io.read(str(zeo5_xyz)))

    t4r_angles_list, t4r_sisi_list = [], []
    for topo in ["AST_T4R", "BEC_T4R", "LTA_T4R"]:
        cif = None
        for m in MODELS:
            cand = RAW_DIR / "mlff_runs" / m / "Test_06_Extra_Large_Pore" / topo / "outputs_optimization" / "optimized.cif"
            if cand.exists():
                cif = cand
                break
        if cif is None:
            cand = RAW_DIR / "mlff_runs" / "MACE-SiO2" / "Test_06_Extra_Large_Pore" / topo / f"{topo}.cif"
            if cand.exists():
                cif = cand
        if cif is not None:
            ang, sisi = get_siosi_and_sisi(ase.io.read(str(cif)))
            t4r_angles_list.append(ang)
            t4r_sisi_list.append(sisi)

    np.savez(
        out_dir / "T06_SBU_strain_scale_4MR_T4R.npz",
        fau_angles=fau_angles,
        fau_sisi=fau_sisi,
        t4r_angles=np.concatenate(t4r_angles_list),
        t4r_sisi=np.concatenate(t4r_sisi_list),
        zeo5_angles=zeo5_angles,
        zeo5_sisi=zeo5_sisi,
    )
    print("Wrote T06_SBU_strain_scale_4MR_T4R.npz (6 arrays)")


def main():
    out_dir = DATA_DIR / "T06_extra_large_pore"
    out_dir.mkdir(parents=True, exist_ok=True)
    process_sbu_series(
        ["AST_D4R", "BEC_D4R", "LTA_D4R"],
        out_dir / "T06_D4R_preservation_summary.tsv",
        out_dir / "T06_D4R_trajectories.tsv",
        is_d4r_only=True,
    )
    process_sbu_series(
        ["AST_T4R", "BEC_T4R", "LTA_T4R"],
        out_dir / "T06_D4R_T4R_preservation_summary.tsv",
        out_dir / "T06_D4R_T4R_trajectories.tsv",
        is_d4r_only=False,
    )
    build_t4r_npz_and_stability(out_dir)
    build_strain_scale_npz(out_dir)


if __name__ == "__main__":
    main()
