#!/usr/bin/env python3
"""
Render publication-quality VMD + Tachyon raytraced SiO4 polyhedral (tetrahedral)
snapshots for AFI, PWN, and JU-87, and assemble:
  1. F01e_structure_showcase_vmd.{pdf,png}
  2. F07_JU87_structure_and_nlc_vmd.{pdf,png}
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
from ase.data.colors import jmol_colors
from ase.io import read
from ase.neighborlist import neighbor_list
from PIL import Image

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import FIGURES_DIR, RAW_DIR

_PLOTTING_DIR = Path(__file__).resolve().parent
if str(_PLOTTING_DIR) not in sys.path:
    sys.path.insert(0, str(_PLOTTING_DIR))

from plot_structure_snapshots import (
    collect_tetrahedra,
    draw_double_arrow,
    find_3mr_si_indices,
    find_pwn_8mr_window,
    make_camera,
)

VMD_BIN = "/usr/local/bin/vmd"
TACHYON_BIN = "/usr/local/lib/vmd/tachyon_LINUXAMD64"

SI_HEX = "#f0c8a0"
O_HEX = "#ff0d0d"
SI_EDGE = "#7a5836"
SI_RGB = mcolors.to_rgb(SI_HEX)
FRM_RGB = mcolors.to_rgb("#8ea8c2")
O_RGB = mcolors.to_rgb(O_HEX)


def write_cluster_pdb(tets, center, cam, highlight_orig_si, pdb_path: Path):
    """Write pre-oriented camera-frame SiO4 tetrahedra cluster to a PDB for VMD."""
    r_vec, u_vec, f_vec = cam
    highlight_orig_si = set(highlight_orig_si or ())

    si_records = []
    o_coords = []
    for orig_i, si_pos, verts in tets:
        rel_si = si_pos - center
        si_cam = np.array([np.dot(rel_si, r_vec), np.dot(rel_si, u_vec), np.dot(rel_si, f_vec)])
        resname = "MOT" if orig_i in highlight_orig_si else "FRM"
        si_records.append((resname, si_cam))

        for v in verts:
            rel_v = v - center
            v_cam = np.array([np.dot(rel_v, r_vec), np.dot(rel_v, u_vec), np.dot(rel_v, f_vec)])
            if not any(np.linalg.norm(v_cam - q) < 0.12 for q in o_coords):
                o_coords.append(v_cam)

    has_frm = any(r == "FRM" for r, _ in si_records)
    has_mot = any(r == "MOT" for r, _ in si_records)

    lines = []
    serial = 1
    resid = 1
    for resname, xyz in si_records:
        lines.append(
            f"ATOM  {serial:5d}  Si  {resname:3s} A{resid:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          Si  \n"
        )
        serial += 1
        resid += 1
    for xyz in o_coords:
        lines.append(
            f"ATOM  {serial:5d}  O   OXY A{resid:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           O  \n"
        )
        serial += 1
        resid += 1
    lines.append("END\n")
    pdb_path.write_text("".join(lines))
    return has_mot, has_frm


def render_vmd_scene(pdb_path: Path, out_png: Path, half_extent: float, has_mot: bool, has_frm: bool, res=1400):
    """Run VMD in text mode to export a Tachyon scene and raytrace it to a PNG."""
    work = pdb_path.parent
    stem = pdb_path.stem
    tcl_path = work / f"{stem}.tcl"
    dat_path = work / f"{stem}.dat"
    tga_path = work / f"{stem}.tga"

    scale_val = 1.25 / half_extent
    id_mat = "{{1 0 0 0} {0 1 0 0} {0 0 1 0} {0 0 0 1}}"
    sc_mat = f"{{{{{scale_val:.6f} 0 0 0}} {{0 {scale_val:.6f} 0 0}} {{0 0 {scale_val:.6f} 0}} {{0 0 0 1}}}}"

    rep_cmds = ["mol delrep 0 top"]
    rep_idx = 0
    if has_frm:
        rep_cmds.append(f"mol addrep top")
        rep_cmds.append(f"mol modselect {rep_idx} top {{resname FRM}}")
        rep_cmds.append(f"mol modstyle {rep_idx} top Polyhedra 1.95")
        rep_cmds.append(f"mol modcolor {rep_idx} top ColorID 24")
        rep_cmds.append(f"mol modmaterial {rep_idx} top AOChalky")
        rep_idx += 1
    if has_mot:
        rep_cmds.append(f"mol addrep top")
        rep_cmds.append(f"mol modselect {rep_idx} top {{resname MOT}}")
        rep_cmds.append(f"mol modstyle {rep_idx} top Polyhedra 1.95")
        rep_cmds.append(f"mol modcolor {rep_idx} top ColorID 23")
        rep_cmds.append(f"mol modmaterial {rep_idx} top AOChalky")
        rep_idx += 1

    tcl = f"""display projection Orthographic
display depthcue off
axes location Off
color Display Background white
display ambientocclusion on
display aoambient 0.45
display aodirect 0.65
display shadows on

material change ambient AOChalky 0.10
material change diffuse AOChalky 0.76
material change specular AOChalky 0.16
material change shininess AOChalky 0.40

color change rgb 23 {SI_RGB[0]:.4f} {SI_RGB[1]:.4f} {SI_RGB[2]:.4f}
color change rgb 24 {FRM_RGB[0]:.4f} {FRM_RGB[1]:.4f} {FRM_RGB[2]:.4f}
color change rgb 25 {O_RGB[0]:.4f} {O_RGB[1]:.4f} {O_RGB[2]:.4f}

mol new {pdb_path} type pdb waitfor all
{chr(10).join(rep_cmds)}

molinfo top set center_matrix {{{id_mat}}}
molinfo top set rotate_matrix {{{id_mat}}}
molinfo top set global_matrix {{{id_mat}}}
molinfo top set scale_matrix {sc_mat}

render Tachyon {dat_path}
quit
"""
    tcl_path.write_text(tcl)
    subprocess.run([VMD_BIN, "-dispdev", "text", "-e", str(tcl_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        [TACHYON_BIN, str(dat_path), "-aasamples", "12", "-res", str(res), str(res), "-format", "TARGA", "-o", str(tga_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    img = Image.open(tga_path).convert("RGB")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def trim_and_place(ax, png_path: Path, half_extent: float, x_center: float = 0.0, y_center: float = 0.0, zorder: int = 1):
    """Place a VMD orthographic render at its exact physical Angstrom extent."""
    arr = np.asarray(Image.open(png_path))
    ext = half_extent / 0.86
    ax.imshow(
        arr,
        extent=[x_center - ext, x_center + ext, y_center - ext, y_center + ext],
        interpolation="lanczos",
        zorder=zorder,
    )


def main():
    st.use()
    mace_dir = RAW_DIR / "mlff_runs" / "MACE-SiO2"
    afi0 = read(mace_dir / "Test_08_AFI_Pressure/outputs_bfgs_rfo_no_sym/compression/optimized_0.0GPa.cif")
    afi5 = read(mace_dir / "Test_08_AFI_Pressure/outputs_bfgs_rfo_no_sym/compression/optimized_5.0GPa.cif")
    pwn0 = read(mace_dir / "Test_13_PWN/outputs_optimization/compression/optimized_0.0GPa.cif")
    pwn2 = read(mace_dir / "Test_13_PWN/outputs_optimization/compression/optimized_2.0GPa.cif")
    ju87 = read(mace_dir / "Test_10_JU_Pressure/outputs_optimization/negat_00.40GPa/optimized.cif")

    snap_dir = Path(__file__).resolve().parents[2] / "manuscript_vmd_tmp"
    # Save individual raw VMD renders in manuscript/images/other/vmd_snapshots/
    repo_root = Path(__file__).resolve().parents[3]
    vmd_out_dir = repo_root / "manuscript" / "images" / "other" / "vmd_snapshots"
    vmd_out_dir.mkdir(parents=True, exist_ok=True)

    cam_c = make_camera((0, 0, 1), up_hint=(0, 1, 0), tilt_deg=(3.0, -3.0))
    cam_side = make_camera((1, 0, 0), up_hint=(0, 0, 1), tilt_deg=(4.0, 2.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Render AFI 0 GPa & 5 GPa (half_extent = 7.6 A)
        afi_extent = 7.6
        for tag, atoms in [("AFI_0GPa", afi0), ("AFI_5GPa", afi5)]:
            _, tets = collect_tetrahedra(atoms, sc_reps=(3, 3, 2))
            center = atoms.cell.array.T @ np.array([1.0, 1.0, 0.5])
            syms = np.array(atoms.get_chemical_symbols())
            si_idx = np.where(syms == "Si")[0]
            spos = atoms.get_scaled_positions()[si_idx]
            dxy = spos[:, :2] - np.round(spos[:, :2])
            rxy = np.linalg.norm(dxy @ atoms.cell.array[:2, :2], axis=1)
            inner_si = set(si_idx[np.argsort(rxy)[:24]].tolist())
            sub = [
                (oi, sp, v) for oi, sp, v in tets
                if (np.dot(sp - center, cam_c[0]) ** 2 + np.dot(sp - center, cam_c[1]) ** 2) <= 6.8 ** 2
                and -5.5 <= np.dot(sp - center, cam_c[2]) <= 5.5
            ]
            pdb_p = tmp / f"{tag}.pdb"
            hm, hf = write_cluster_pdb(sub, center, cam_c, inner_si, pdb_p)
            render_vmd_scene(pdb_p, vmd_out_dir / f"vmd_{tag}.png", afi_extent, hm, hf)

        # 2. Render PWN 0 GPa & 2 GPa (half_extent = 7.2 A)
        pwn_extent = 7.2
        _, cam_pwn, _ = find_pwn_8mr_window(pwn2)
        for tag, atoms in [("PWN_0GPa", pwn0), ("PWN_2GPa", pwn2)]:
            _, tets = collect_tetrahedra(atoms, sc_reps=(2, 2, 2))
            w_center, _, w_si = find_pwn_8mr_window(atoms)
            sub = [
                (oi, sp, v) for oi, sp, v in tets
                if oi in w_si
                and (np.dot(sp - w_center, cam_pwn[0]) ** 2 + np.dot(sp - w_center, cam_pwn[1]) ** 2) <= 6.2 ** 2
                and abs(np.dot(sp - w_center, cam_pwn[2])) <= 2.5
            ]
            pdb_p = tmp / f"{tag}.pdb"
            hm, hf = write_cluster_pdb(sub, w_center, cam_pwn, w_si, pdb_p)
            render_vmd_scene(pdb_p, vmd_out_dir / f"vmd_{tag}.png", pwn_extent, hm, hf)

        # 3. Render JU-87 [001] top view (half_extent = 11.4 A)
        ju_top_extent = 11.4
        _, tets_ju = collect_tetrahedra(ju87, sc_reps=(3, 3, 1))
        hi_3mr, rings3 = find_3mr_si_indices(ju87)
        center_ju = ju87.cell.array.T @ np.array([1.0, 1.0, 0.5])
        sub_ju_top = [
            (oi, sp, v) for oi, sp, v in tets_ju
            if (sp[0] - center_ju[0]) ** 2 + (sp[1] - center_ju[1]) ** 2 <= 9.6 ** 2
            and abs(sp[2] - center_ju[2]) <= 9.5
        ]
        pdb_jt = tmp / "JU87_top.pdb"
        hm, hf = write_cluster_pdb(sub_ju_top, center_ju, cam_c, hi_3mr, pdb_jt)
        render_vmd_scene(pdb_jt, vmd_out_dir / "vmd_JU87_top.png", ju_top_extent, hm, hf, res=1600)

        # 4. Render JU-87 [100] side view (half_extent = 10.6 A)
        ju_side_extent = 10.6
        _, tets_side = collect_tetrahedra(ju87, sc_reps=(3, 3, 2))
        center_side = ju87.cell.array.T @ np.array([1.0, 1.0, 1.0])
        sub_ju_side = [
            (oi, sp, v) for oi, sp, v in tets_side
            if abs(sp[2] - center_side[2]) <= 6.2
            and abs(float(np.dot(sp - center_side, cam_side[0]))) <= 8.4
            and abs(float(np.dot(sp - center_side, cam_side[2]))) <= 6.5
        ]
        pdb_js = tmp / "JU87_side.pdb"
        hm, hf = write_cluster_pdb(sub_ju_side, center_side, cam_side, hi_3mr, pdb_js)
        render_vmd_scene(pdb_js, vmd_out_dir / "vmd_JU87_side.png", ju_side_extent, hm, hf, res=1600)

    # === Assemble F01e_structure_showcase_vmd ===
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.75))

    ax_a = axes[0]
    trim_and_place(ax_a, vmd_out_dir / "vmd_AFI_0GPa.png", afi_extent, x_center=-7.2)
    trim_and_place(ax_a, vmd_out_dir / "vmd_AFI_5GPa.png", afi_extent, x_center=7.2)
    ax_a.text(-7.2, -8.2, "0 GPa\n(circular)", ha="center", va="top", fontsize=6.5)
    ax_a.text(7.2, -8.2, "5 GPa\n(ovalized)", ha="center", va="top", fontsize=6.5)
    ax_a.set_xlim(-14.6, 14.6)
    ax_a.set_ylim(-11.8, 8.2)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    ax_a.text(0.5, 1.01, "AFI (12MR channel)", transform=ax_a.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    st.panel_label(ax_a, "a", x=0.0, y=1.02)

    ax_b = axes[1]
    trim_and_place(ax_b, vmd_out_dir / "vmd_PWN_0GPa.png", pwn_extent, x_center=-6.8)
    trim_and_place(ax_b, vmd_out_dir / "vmd_PWN_2GPa.png", pwn_extent, x_center=6.8)
    draw_double_arrow(ax_b, (6.8 - 2.9, 0.0), (6.8 + 2.9, 0.0), color=O_HEX, lw=1.6, mutation_scale=11)
    draw_double_arrow(ax_b, (6.8, -1.55), (6.8, 1.55), color="#111111", lw=1.6, mutation_scale=10)
    ax_b.text(-6.8, -8.2, "0 GPa\n($Im\\bar{3}m$)", ha="center", va="top", fontsize=6.5)
    ax_b.text(6.8, -8.2, "2 GPa\n($I\\bar{4}3m$)", ha="center", va="top", fontsize=6.5)
    ax_b.set_xlim(-13.8, 13.8)
    ax_b.set_ylim(-11.8, 8.2)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    ax_b.text(0.5, 1.01, "PWN (8MR collapse)", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    st.panel_label(ax_b, "b", x=0.0, y=1.02)

    ax_c = axes[2]
    trim_and_place(ax_c, vmd_out_dir / "vmd_JU87_top.png", ju_top_extent)
    ax_c.text(0.0, 0.0, "18MR\nchannel", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#27435c")
    ax_c.text(0.0, -11.8, r"3MR (highlighted) $\rightarrow$ NLC ($\Delta c = +0.56\%$)", ha="center", va="top", fontsize=6.5)
    ax_c.set_xlim(-12.2, 12.2)
    ax_c.set_ylim(-14.6, 11.4)
    ax_c.set_aspect("equal")
    ax_c.axis("off")
    ax_c.text(0.5, 1.01, "JU-87 (18MR / 3MR)", transform=ax_c.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    st.panel_label(ax_c, "c", x=0.0, y=1.02)

    st.save(fig, str(FIGURES_DIR / "F01e_structure_showcase_vmd"))
    plt.close(fig)
    print("Saved F01e_structure_showcase_vmd.{pdf,png}")

    # === Assemble F07_JU87_structure_and_nlc_vmd ===
    fig, axes = plt.subplots(1, 3, figsize=(st.W2, 2.55))

    ax_a = axes[0]
    trim_and_place(ax_a, vmd_out_dir / "vmd_JU87_top.png", ju_top_extent)
    ax_a.text(0.0, 0.0, "18MR\n(~12 Å)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#27435c")
    for ang in [45, 135, 225, 315]:
        rad = np.radians(ang)
        p_out = (10.5 * np.cos(rad), 10.5 * np.sin(rad))
        p_in = (7.2 * np.cos(rad), 7.2 * np.sin(rad))
        ax_a.add_patch(FancyArrowPatch(p_out, p_in, arrowstyle="-|>", color="#111111", lw=1.2, mutation_scale=9, zorder=10))
    ax_a.text(0.0, -11.6, r"$\Delta a, b = -5.1\%$ (in-plane)", ha="center", va="top", fontsize=6.5)
    ax_a.set_xlim(-11.5, 11.5)
    ax_a.set_ylim(-13.8, 11.5)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    st.panel_label(ax_a, "a", x=0.0, y=1.02)

    # Panel b: zoomed 3MR ball-and-stick with ASE colors + altitude h
    ax_b = axes[1]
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

    ax_b.add_patch(Polygon(tri_2d, closed=True, facecolor=SI_HEX, alpha=0.30, edgecolor="#9e6d3b", lw=1.2, ls="--", zorder=2))
    for a_i, b_i, oxy in o_pts:
        ax_b.plot([tri_2d[a_i, 0], oxy[0]], [tri_2d[a_i, 1], oxy[1]], color="0.35", lw=1.8, zorder=3)
        ax_b.plot([tri_2d[b_i, 0], oxy[0]], [tri_2d[b_i, 1], oxy[1]], color="0.35", lw=1.8, zorder=3)
        ax_b.add_patch(Circle(oxy, 0.24, facecolor=O_HEX, edgecolor="#7a0000", lw=0.7, zorder=5))
    for xy in tri_2d:
        ax_b.add_patch(Circle(xy, 0.34, facecolor=SI_HEX, edgecolor=SI_EDGE, lw=0.8, zorder=6))
    base_mid = 0.5 * (tri_2d[0] + tri_2d[1])
    h_val = float(np.linalg.norm(tri_2d[2] - base_mid))
    draw_double_arrow(ax_b, base_mid, tri_2d[2], color="#6e4720", lw=1.3, mutation_scale=8)
    ax_b.text(tri_2d[2, 0] + 0.20, 0.5 * (base_mid[1] + tri_2d[2, 1]), f"$h = {h_val:.2f}$ Å", ha="left", va="center", fontsize=6.8, color="#6e4720", fontweight="bold")
    ax_b.add_patch(Circle((1.7, 1.95), 0.16, facecolor=SI_HEX, edgecolor=SI_EDGE, lw=0.6, zorder=6))
    ax_b.text(1.98, 1.95, "Si", va="center", ha="left", fontsize=6.2)
    ax_b.add_patch(Circle((1.7, 1.50), 0.14, facecolor=O_HEX, edgecolor="#7a0000", lw=0.6, zorder=6))
    ax_b.text(1.98, 1.50, "O", va="center", ha="left", fontsize=6.2)
    ax_b.text(0.0, -2.15, "3MR Si-triangle altitude", ha="center", va="top", fontsize=6.5)
    ax_b.set_xlim(-2.6, 2.8)
    ax_b.set_ylim(-2.55, 2.35)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    st.panel_label(ax_b, "b", x=0.0, y=1.02)

    ax_c = axes[2]
    trim_and_place(ax_c, vmd_out_dir / "vmd_JU87_side.png", ju_side_extent)
    ax_c.add_patch(FancyArrowPatch((-11.2, 0.0), (-8.2, 0.0), arrowstyle="-|>", color="#111111", lw=1.2, mutation_scale=9, zorder=10))
    ax_c.add_patch(FancyArrowPatch((11.2, 0.0), (8.2, 0.0), arrowstyle="-|>", color="#111111", lw=1.2, mutation_scale=9, zorder=10))
    ax_c.add_patch(FancyArrowPatch((0.0, 7.7), (0.0, 10.9), arrowstyle="-|>", color="#d62728", lw=1.5, mutation_scale=9, zorder=10))
    ax_c.add_patch(FancyArrowPatch((0.0, -7.7), (0.0, -10.9), arrowstyle="-|>", color="#d62728", lw=1.5, mutation_scale=9, zorder=10))
    ax_c.text(0.6, 9.6, r"$+c$ ($\Delta c = +0.56\%$)", ha="left", va="center", fontsize=6.4, color="#d62728", fontweight="bold")
    ax_c.text(0.0, -11.6, r"Hydrostatic $P \rightarrow$ axial NLC", ha="center", va="top", fontsize=6.5)
    ax_c.set_xlim(-11.5, 11.5)
    ax_c.set_ylim(-13.8, 11.5)
    ax_c.set_aspect("equal")
    ax_c.axis("off")
    st.panel_label(ax_c, "c", x=0.0, y=1.02)

    st.save(fig, str(FIGURES_DIR / "F07_JU87_structure_and_nlc_vmd"))
    plt.close(fig)
    print("Saved F07_JU87_structure_and_nlc_vmd.{pdf,png}")


if __name__ == "__main__":
    main()
