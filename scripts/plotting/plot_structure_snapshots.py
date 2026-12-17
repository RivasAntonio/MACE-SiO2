#!/usr/bin/env python3
"""
Render publication-quality 3D shaded SiO4 polyhedral structure snapshots:
  1. F01e_structure_showcase.{pdf,png}       -- 3-panel flagship roadmap (AFI, PWN, JU-87)
  2. F07_JU87_structure_and_nlc.{pdf,png}    -- 3-panel JU-87 structure + 3MR altitude + NLC
  3. F01e_F07_structures_combined.{pdf,png}  -- 2-row merged showcase (AFI, PWN, JU-87 top/3MR/side)
  4. Individual standalone subplots:
       - F01e_sub_AFI_12MR.{pdf,png}
       - F01e_sub_PWN_8MR.{pdf,png}
       - F01e_sub_JU87_18MR_3MR.{pdf,png}
       - F07_sub_JU87_top_18MR.{pdf,png}
       - F07_sub_JU87_3MR_altitude.{pdf,png}
       - F07_sub_JU87_side_NLC.{pdf,png}
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
from ase.data.colors import jmol_colors
from ase.io import read
from ase.neighborlist import neighbor_list

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import FIGURES_DIR, RAW_DIR

_PROC_DIR = _SCRIPTS_ROOT / "processing"
if str(_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(_PROC_DIR))
import ring_distorsion as rd

ASE_SI = mcolors.to_hex(jmol_colors[14])  # #f0c8a0
ASE_O = mcolors.to_hex(jmol_colors[8])    # #ff0d0d


def make_camera(view_dir, up_hint=(0, 1, 0), tilt_deg=(0.0, 0.0)):
    """Orthonormal camera basis (right, up, forward) with optional small yaw/pitch tilt."""
    f = np.asarray(view_dir, dtype=float)
    f /= np.linalg.norm(f)
    u = np.asarray(up_hint, dtype=float)
    if abs(np.dot(f, u)) > 0.98:
        u = np.array([0.0, 0.0, 1.0])
    r = np.cross(u, f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    u /= np.linalg.norm(u)

    yaw, pitch = np.radians(tilt_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    f2 = cy * f + sy * r
    r2 = -sy * f + cy * r
    f3 = cp * f2 + sp * u
    u3 = -sp * f2 + cp * u
    return r2, u3, f3


def collect_tetrahedra(atoms, sc_reps=(3, 3, 2), si_cutoff=2.0):
    """Build complete SiO4 tetrahedra in a periodic supercell with original unit-cell Si index."""
    n_orig = len(atoms)
    sc = atoms.repeat(sc_reps)
    orig_idx = np.tile(np.arange(n_orig), int(np.prod(sc_reps)))
    syms = np.array(sc.get_chemical_symbols())
    pos = sc.get_positions()

    ii, jj, DD = neighbor_list("ijD", sc, cutoff=si_cutoff)
    tets = []
    for si_i in np.where(syms == "Si")[0]:
        m = (ii == si_i) & (syms[jj] == "O")
        if np.sum(m) != 4:
            continue
        o_vecs = DD[m]
        norms = np.linalg.norm(o_vecs, axis=1)
        order = np.argsort(norms)[:4]
        verts = pos[si_i] + o_vecs[order]
        tets.append((int(orig_idx[si_i]), pos[si_i].copy(), verts))
    return sc, tets


def render_polyhedra(
    ax,
    tets,
    center,
    cam,
    highlight_orig_si=None,
    clip_radius=None,
    z_slab=None,
    base_hex="#8ea8c2",
    edge_base="#32485e",
    hi_hex=ASE_SI,
    edge_hi="#7a5836",
    lw=0.45,
):
    """Render depth-sorted Lambertian-shaded SiO4 tetrahedra onto a 2D matplotlib axis."""
    r_vec, u_vec, f_vec = cam
    highlight_orig_si = set(highlight_orig_si or ())
    light = np.array([-0.32, 0.42, 0.85])
    light /= np.linalg.norm(light)

    base_rgb = np.array(mcolors.to_rgb(base_hex))
    hi_rgb = np.array(mcolors.to_rgb(hi_hex))

    cam_tets = []
    for orig_i, si_pos, verts in tets:
        rel_si = si_pos - center
        x = float(np.dot(rel_si, r_vec))
        y = float(np.dot(rel_si, u_vec))
        z = float(np.dot(rel_si, f_vec))
        if clip_radius is not None and (x * x + y * y) > (clip_radius + 1.8) ** 2:
            continue
        if z_slab is not None and not (z_slab[0] <= z <= z_slab[1]):
            continue
        rel_v = verts - center
        v_cam = np.column_stack([rel_v @ r_vec, rel_v @ u_vec, rel_v @ f_vec])
        cam_tets.append((orig_i, v_cam))

    if not cam_tets:
        return

    zs_all = [v[:, 2].mean() for _, v in cam_tets]
    z_min, z_max = min(zs_all), max(zs_all)
    z_span = max(z_max - z_min, 1e-6)

    faces, face_colors, edge_colors, depths = [], [], [], []
    tri_idx = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    for orig_i, v_cam in cam_tets:
        is_hi = orig_i in highlight_orig_si
        c0 = hi_rgb if is_hi else base_rgb
        ec = edge_hi if is_hi else edge_base
        tet_center = v_cam.mean(axis=0)
        z_norm = (tet_center[2] - z_min) / z_span
        depth_fade = 0.82 + 0.18 * z_norm

        for a, b, c in tri_idx:
            tri = v_cam[[a, b, c]]
            nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            nlen = np.linalg.norm(nrm)
            if nlen < 1e-8:
                continue
            nrm /= nlen
            if np.dot(nrm, tri.mean(axis=0) - tet_center) < 0:
                nrm = -nrm
            if nrm[2] <= 0.0:
                continue
            lambert = max(0.0, float(np.dot(nrm, light)))
            shade = (0.42 + 0.62 * lambert) * depth_fade
            rgb = np.clip(c0 * shade, 0.0, 1.0)
            faces.append(tri[:, :2])
            face_colors.append((*rgb, 1.0))
            edge_colors.append(ec)
            depths.append(float(tri[:, 2].mean()))

    order = np.argsort(depths)
    coll = PolyCollection(
        [faces[i] for i in order],
        facecolors=[face_colors[i] for i in order],
        edgecolors=[edge_colors[i] for i in order],
        linewidths=lw,
        joinstyle="round",
        zorder=2,
    )
    ax.add_collection(coll)


def find_3mr_si_indices(atoms, cutoff=2.0):
    """Return set of Si indices participating in 3-membered rings."""
    ii, jj, S = neighbor_list("ijS", atoms, cutoff=cutoff)
    syms = np.array(atoms.get_chemical_symbols())
    si_adj = {}
    for o_idx in np.where(syms == "O")[0]:
        m = (ii == o_idx) & (syms[jj] == "Si")
        nbrs = jj[m]
        shifts = S[m]
        if len(nbrs) == 2:
            s1, s2 = int(nbrs[0]), int(nbrs[1])
            ds = tuple((shifts[1] - shifts[0]).tolist())
            ds_neg = tuple((shifts[0] - shifts[1]).tolist())
            si_adj.setdefault(s1, set()).add((s2, ds))
            si_adj.setdefault(s2, set()).add((s1, ds_neg))

    rings3, seen = [], set()
    for s1, n1 in si_adj.items():
        for s2, sh12 in n1:
            for s3, sh23 in si_adj.get(s2, ()):
                sh13 = tuple(np.array(sh12) + np.array(sh23))
                if (s3, sh13) in n1:
                    key = tuple(sorted([s1, s2, s3]))
                    if key not in seen:
                        seen.add(key)
                        rings3.append((s1, s2, s3))
    return {s for tri in rings3 for s in tri}, rings3


def find_pwn_8mr_window(atoms, cyc=(0, 192, 77, 74, 196, 4, 100, 96)):
    """Return unwrapped 8MR center in a 2x2x2 supercell, SVD camera, and 8 Si indices."""
    pos_si = atoms.get_positions()[np.array(atoms.get_chemical_symbols()) == "Si"]
    cell = atoms.cell.array
    pts = rd.unwrap_cycle_coords(cyc, pos_si, cell)
    cen_unit = pts.mean(axis=0)
    cen_sc = cen_unit + cell.T @ np.array([1.0, 1.0, 1.0])
    si_atom_indices = np.where(np.array(atoms.get_chemical_symbols()) == "Si")[0]
    hi_si = {int(si_atom_indices[k]) for k in cyc}
    _, _, vh = np.linalg.svd(pts - cen_unit)
    r_vec, u_vec, f_vec = vh[0], vh[1], vh[2]
    if f_vec[2] < 0:
        f_vec = -f_vec
    if np.dot(np.cross(r_vec, u_vec), f_vec) < 0:
        u_vec = -u_vec
    return cen_sc, (r_vec, u_vec, f_vec), hi_si


def draw_double_arrow(ax, p1, p2, color="#d62728", lw=1.1, mutation_scale=7):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<->", color=color, lw=lw, mutation_scale=mutation_scale, zorder=10))


def draw_afi_12mr(ax, afi0, afi5, cam_c, show_title=True):
    for atoms, tag, x_off in [(afi0, "0 GPa\n(circular)", -7.2), (afi5, "5 GPa\n(ovalized)", 7.2)]:
        _, tets = collect_tetrahedra(atoms, sc_reps=(3, 3, 2))
        center = atoms.cell.array.T @ np.array([1.0, 1.0, 0.5])
        syms = np.array(atoms.get_chemical_symbols())
        si_idx = np.where(syms == "Si")[0]
        spos = atoms.get_scaled_positions()[si_idx]
        dxy = spos[:, :2] - np.round(spos[:, :2])
        rxy = np.linalg.norm(dxy @ atoms.cell.array[:2, :2], axis=1)
        inner_si = set(si_idx[np.argsort(rxy)[:24]].tolist())
        sub_tets = [
            (oi, sp, v) for oi, sp, v in tets
            if float(np.dot(sp - center, cam_c[0])) ** 2 + float(np.dot(sp - center, cam_c[1])) ** 2 <= 6.8 ** 2
        ]
        render_polyhedra(ax, sub_tets, center - cam_c[0] * x_off, cam_c, highlight_orig_si=inner_si, z_slab=(-5.5, 5.5), lw=0.40)
        ax.text(x_off, -8.2, tag, ha="center", va="top", fontsize=6.5)

    ax.set_xlim(-14.6, 14.6)
    ax.set_ylim(-11.8, 8.2)
    ax.set_aspect("equal")
    ax.axis("off")
    if show_title:
        ax.text(0.5, 1.01, "AFI (12MR channel)", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold")


def draw_pwn_8mr(ax, pwn0, pwn2, show_title=True):
    _, cam_pwn, _ = find_pwn_8mr_window(pwn2)
    for sub_idx, (atoms, tag, x_off) in enumerate([(pwn0, "0 GPa\n($Im\\bar{3}m$, $\\Delta \\approx 0$)", -6.8), (pwn2, "2 GPa\n($I\\bar{4}3m$, $\\Delta = 2.2$ Å)", 6.8)]):
        _, tets = collect_tetrahedra(atoms, sc_reps=(2, 2, 2))
        w_center, _, w_si = find_pwn_8mr_window(atoms)
        sub_tets = [
            (oi, sp, v) for oi, sp, v in tets
            if oi in w_si
            and float(np.dot(sp - w_center, cam_pwn[0])) ** 2 + float(np.dot(sp - w_center, cam_pwn[1])) ** 2 <= 6.2 ** 2
            and abs(float(np.dot(sp - w_center, cam_pwn[2]))) <= 2.5
        ]
        render_polyhedra(ax, sub_tets, w_center - cam_pwn[0] * x_off, cam_pwn, highlight_orig_si=w_si, lw=0.45)
        ax.text(x_off, -8.2, tag, ha="center", va="top", fontsize=6.5)
        if sub_idx == 1:
            draw_double_arrow(ax, (x_off - 2.9, 0.0), (x_off + 2.9, 0.0), color=ASE_O, lw=1.6, mutation_scale=11)
            draw_double_arrow(ax, (x_off, -1.55), (x_off, 1.55), color="#111111", lw=1.6, mutation_scale=10)

    ax.set_xlim(-13.8, 13.8)
    ax.set_ylim(-11.8, 8.2)
    ax.set_aspect("equal")
    ax.axis("off")
    if show_title:
        ax.text(0.5, 1.01, "PWN (8MR collapse, unseen)", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold")


def draw_ju87_showcase(ax, ju87, cam_c, show_title=True):
    _, tets_ju = collect_tetrahedra(ju87, sc_reps=(3, 3, 1))
    hi_3mr, _ = find_3mr_si_indices(ju87)
    center_ju = ju87.cell.array.T @ np.array([1.0, 1.0, 0.5])
    tets_ju_sym = [
        (oi, sp, v) for oi, sp, v in tets_ju
        if (sp[0] - center_ju[0]) ** 2 + (sp[1] - center_ju[1]) ** 2 <= 9.6 ** 2
        and abs(sp[2] - center_ju[2]) <= 9.5
    ]
    render_polyhedra(ax, tets_ju_sym, center_ju, cam_c, highlight_orig_si=hi_3mr, lw=0.38)
    ax.text(0.0, 0.0, "18MR\nchannel", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#27435c")
    ax.text(0.0, -11.8, r"3MR (highlighted) $\rightarrow$ NLC ($\Delta c = +0.56\%$)", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-12.2, 12.2)
    ax.set_ylim(-14.6, 11.4)
    ax.set_aspect("equal")
    ax.axis("off")
    if show_title:
        ax.text(0.5, 1.01, "JU-87 (18MR / 3MR)", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold")


def draw_ju87_top_nlc(ax, ju87, cam_top):
    _, tets_ju = collect_tetrahedra(ju87, sc_reps=(3, 3, 1))
    hi_3mr, _ = find_3mr_si_indices(ju87)
    center_ju = ju87.cell.array.T @ np.array([1.0, 1.0, 0.5])
    tets_ju_sym = [
        (oi, sp, v) for oi, sp, v in tets_ju
        if (sp[0] - center_ju[0]) ** 2 + (sp[1] - center_ju[1]) ** 2 <= 9.6 ** 2
        and abs(sp[2] - center_ju[2]) <= 9.5
    ]
    render_polyhedra(ax, tets_ju_sym, center_ju, cam_top, highlight_orig_si=hi_3mr, lw=0.40)
    ax.text(0.0, 0.0, "18MR\n(~12 Å)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#27435c")
    for ang in [45, 135, 225, 315]:
        rad = np.radians(ang)
        ax.add_patch(FancyArrowPatch((10.5 * np.cos(rad), 10.5 * np.sin(rad)), (7.2 * np.cos(rad), 7.2 * np.sin(rad)), arrowstyle="-|>", color="#111111", lw=1.2, mutation_scale=9, zorder=10))
    ax.text(0.0, -11.6, r"$\Delta a, b = -5.1\%$ (in-plane)", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-11.5, 11.5)
    ax.set_ylim(-13.8, 11.5)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_ju87_3mr_altitude(ax, ju87, rings3):
    s1, s2, s3 = rings3[0]
    p1 = np.zeros(3)
    p2 = ju87.get_distance(s1, s2, mic=True, vector=True)
    p3 = ju87.get_distance(s1, s3, mic=True, vector=True)
    tri_3d = np.vstack([p1, p2, p3])
    e1 = p2 - p1
    e1 /= np.linalg.norm(e1)
    nrm = np.cross(e1, p3 - p1)
    nrm /= np.linalg.norm(nrm)
    e2 = np.cross(nrm, e1)
    e2 /= np.linalg.norm(e2)
    tri_2d = np.column_stack([tri_3d @ e1, tri_3d @ e2])
    mean_orig = tri_2d.mean(axis=0)
    tri_2d -= mean_orig
    flipped = tri_2d[2, 1] < tri_2d[0, 1]
    if flipped:
        tri_2d[:, 1] *= -1

    ii, jj, DD = neighbor_list("ijD", ju87, cutoff=2.0)
    syms = np.array(ju87.get_chemical_symbols())
    si_list = [s1, s2, s3]
    si_3d = {s1: p1, s2: p2, s3: p3}
    o_pts = []
    for a_i, b_i in [(0, 1), (1, 2), (2, 0)]:
        sa, sb = si_list[a_i], si_list[b_i]
        oa = {int(jj[k]): DD[k] for k in np.where((ii == sa) & (syms[jj] == "O"))[0]}
        for k in np.where((ii == sb) & (syms[jj] == "O"))[0]:
            ok = int(jj[k])
            if ok in oa:
                pos_o_3d = si_3d[sa] + oa[ok]
                xy = np.array([pos_o_3d @ e1, pos_o_3d @ e2]) - mean_orig
                if flipped:
                    xy[1] *= -1
                o_pts.append((a_i, b_i, xy))
                break

    ax.add_patch(Polygon(tri_2d, closed=True, facecolor=ASE_SI, alpha=0.30, edgecolor="#9e6d3b", lw=1.2, ls="--", zorder=2))
    for a_i, b_i, oxy in o_pts:
        ax.plot([tri_2d[a_i, 0], oxy[0]], [tri_2d[a_i, 1], oxy[1]], color="0.35", lw=1.8, zorder=3)
        ax.plot([tri_2d[b_i, 0], oxy[0]], [tri_2d[b_i, 1], oxy[1]], color="0.35", lw=1.8, zorder=3)
        ax.add_patch(Circle(oxy, 0.24, facecolor=ASE_O, edgecolor="#7a0000", lw=0.7, zorder=5))
    for xy in tri_2d:
        ax.add_patch(Circle(xy, 0.34, facecolor=ASE_SI, edgecolor="#7a5836", lw=0.8, zorder=6))
    base_mid = 0.5 * (tri_2d[0] + tri_2d[1])
    h_val = float(np.linalg.norm(tri_2d[2] - base_mid))
    draw_double_arrow(ax, base_mid, tri_2d[2], color="#6e4720", lw=1.3, mutation_scale=8)
    ax.text(tri_2d[2, 0] + 0.20, 0.5 * (base_mid[1] + tri_2d[2, 1]), f"$h = {h_val:.2f}$ Å", ha="left", va="center", fontsize=6.8, color="#6e4720", fontweight="bold")
    ax.add_patch(Circle((1.7, 1.95), 0.16, facecolor=ASE_SI, edgecolor="#7a5836", lw=0.6, zorder=6))
    ax.text(1.98, 1.95, "Si", va="center", ha="left", fontsize=6.2)
    ax.add_patch(Circle((1.7, 1.50), 0.14, facecolor=ASE_O, edgecolor="#7a0000", lw=0.6, zorder=6))
    ax.text(1.98, 1.50, "O", va="center", ha="left", fontsize=6.2)
    ax.text(0.0, -2.15, "3MR Si-triangle altitude", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-2.6, 2.8)
    ax.set_ylim(-2.55, 2.35)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_ju87_side_nlc(ax, ju87, cam_side):
    hi_3mr, _ = find_3mr_si_indices(ju87)
    _, tets_side = collect_tetrahedra(ju87, sc_reps=(3, 3, 2))
    center_side = ju87.cell.array.T @ np.array([1.0, 1.0, 1.0])
    tets_side_clipped = [
        (oi, sp, v) for oi, sp, v in tets_side
        if abs(sp[2] - center_side[2]) <= 6.2
        and abs(float(np.dot(sp - center_side, cam_side[0]))) <= 8.4
    ]
    render_polyhedra(ax, tets_side_clipped, center_side, cam_side, highlight_orig_si=hi_3mr, z_slab=(-6.5, 6.5), lw=0.38)
    ax.add_patch(FancyArrowPatch((-11.2, 0.0), (-8.2, 0.0), arrowstyle="-|>", color="#111111", lw=1.2, mutation_scale=9, zorder=10))
    ax.add_patch(FancyArrowPatch((11.2, 0.0), (8.2, 0.0), arrowstyle="-|>", color="#111111", lw=1.2, mutation_scale=9, zorder=10))
    ax.add_patch(FancyArrowPatch((0.0, 7.7), (0.0, 10.9), arrowstyle="-|>", color="#d62728", lw=1.5, mutation_scale=9, zorder=10))
    ax.add_patch(FancyArrowPatch((0.0, -7.7), (0.0, -10.9), arrowstyle="-|>", color="#d62728", lw=1.5, mutation_scale=9, zorder=10))
    ax.text(0.6, 9.6, r"$+c$ ($\Delta c = +0.56\%$)", ha="left", va="center", fontsize=6.4, color="#d62728", fontweight="bold")
    ax.text(0.0, -11.6, r"Hydrostatic $P \rightarrow$ axial NLC", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-11.5, 11.5)
    ax.set_ylim(-13.8, 11.5)
    ax.set_aspect("equal")
    ax.axis("off")


def save_single(draw_fn, figsize, out_stem):
    fig, ax = plt.subplots(figsize=figsize)
    draw_fn(ax)
    st.save(fig, str(FIGURES_DIR / out_stem))
    plt.close(fig)


def main():
    st.use()
    mace_dir = RAW_DIR / "mlff_runs" / "MACE-SiO2"
    afi0 = read(mace_dir / "Test_08_AFI_Pressure/outputs_bfgs_rfo_no_sym/compression/optimized_0.0GPa.cif")
    afi5 = read(mace_dir / "Test_08_AFI_Pressure/outputs_bfgs_rfo_no_sym/compression/optimized_5.0GPa.cif")
    pwn0 = read(mace_dir / "Test_13_PWN/outputs_optimization/compression/optimized_0.0GPa.cif")
    pwn2 = read(mace_dir / "Test_13_PWN/outputs_optimization/compression/optimized_2.0GPa.cif")
    ju87 = read(mace_dir / "Test_10_JU_Pressure/outputs_optimization/negat_00.40GPa/optimized.cif")
    _, rings3 = find_3mr_si_indices(ju87)

    cam_c = make_camera((0, 0, 1), up_hint=(0, 1, 0), tilt_deg=(3.0, -3.0))
    cam_side = make_camera((1, 0, 0), up_hint=(0, 0, 1), tilt_deg=(4.0, 2.0))

    # 1. F01e_structure_showcase (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.75))
    draw_afi_12mr(axes[0], afi0, afi5, cam_c, show_title=True)
    st.panel_label(axes[0], "a", x=0.0, y=1.02)
    draw_pwn_8mr(axes[1], pwn0, pwn2, show_title=True)
    st.panel_label(axes[1], "b", x=0.0, y=1.02)
    draw_ju87_showcase(axes[2], ju87, cam_c, show_title=True)
    st.panel_label(axes[2], "c", x=0.0, y=1.02)
    st.save(fig, str(FIGURES_DIR / "F01e_structure_showcase"))
    plt.close(fig)

    # 2. F07_JU87_structure_and_nlc (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.55))
    draw_ju87_top_nlc(axes[0], ju87, cam_c)
    st.panel_label(axes[0], "a", x=0.0, y=1.02)
    draw_ju87_3mr_altitude(axes[1], ju87, rings3)
    st.panel_label(axes[1], "b", x=0.0, y=1.02)
    draw_ju87_side_nlc(axes[2], ju87, cam_side)
    st.panel_label(axes[2], "c", x=0.0, y=1.02)
    st.save(fig, str(FIGURES_DIR / "F07_JU87_structure_and_nlc"))
    plt.close(fig)

    # 3. Merged 2-row figure: F01e_F07_structures_combined
    fig = plt.figure(figsize=(st.W2, 5.15))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.05, 1.0])
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_c = fig.add_subplot(gs[1, 0:2])
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_e = fig.add_subplot(gs[1, 4:6])

    draw_afi_12mr(ax_a, afi0, afi5, cam_c, show_title=True)
    st.panel_label(ax_a, "a", x=0.0, y=1.02)
    draw_pwn_8mr(ax_b, pwn0, pwn2, show_title=True)
    st.panel_label(ax_b, "b", x=0.0, y=1.02)
    draw_ju87_top_nlc(ax_c, ju87, cam_c)
    st.panel_label(ax_c, "c", x=0.0, y=1.02)
    draw_ju87_3mr_altitude(ax_d, ju87, rings3)
    st.panel_label(ax_d, "d", x=0.0, y=1.02)
    draw_ju87_side_nlc(ax_e, ju87, cam_side)
    st.panel_label(ax_e, "e", x=0.0, y=1.02)
    st.save(fig, str(FIGURES_DIR / "F01e_F07_structures_combined"))
    plt.close(fig)

    # 4. Individual standalone subplots (no panel letters)
    save_single(lambda ax: draw_afi_12mr(ax, afi0, afi5, cam_c, show_title=True), (st.W1, 2.35), "F01e_sub_AFI_12MR")
    save_single(lambda ax: draw_pwn_8mr(ax, pwn0, pwn2, show_title=True), (st.W1, 2.35), "F01e_sub_PWN_8MR")
    save_single(lambda ax: draw_ju87_showcase(ax, ju87, cam_c, show_title=True), (st.W1 * 0.85, 2.65), "F01e_sub_JU87_18MR_3MR")
    save_single(lambda ax: draw_ju87_top_nlc(ax, ju87, cam_c), (st.W1 * 0.85, 2.60), "F07_sub_JU87_top_18MR")
    save_single(lambda ax: draw_ju87_3mr_altitude(ax, ju87, rings3), (st.W1 * 0.85, 2.55), "F07_sub_JU87_3MR_altitude")
    save_single(lambda ax: draw_ju87_side_nlc(ax, ju87, cam_side), (st.W1 * 0.85, 2.60), "F07_sub_JU87_side_NLC")
    print("Saved F01e, F07, F01e_F07_structures_combined, and 6 standalone subplots.{pdf,png}")


if __name__ == "__main__":
    main()
