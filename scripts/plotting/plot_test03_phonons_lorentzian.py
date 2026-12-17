#!/usr/bin/env python3
"""
Plot Test 03 LTA Phonon DOS (200-600 cm^-1 ring-mode region) with Lorentzian broadening
using mace_sio2_style.
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.signal import fftconvolve

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

EXP_PEAKS = [333.0, 403.0, 432.0, 506.0]
MODELS = [("DeepMD", "dp"), ("MACE-SiO2", "sio2"), ("MACE-m0", "mp0")]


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


def lorentzian_broaden(y, dx, gamma):
    if dx == 0 or len(y) < 3:
        return y
    half_width = int(max(5, np.ceil(50 * gamma / abs(dx))))
    x = np.arange(-half_width, half_width + 1) * dx
    kernel = (gamma / np.pi) / (x ** 2 + gamma ** 2)
    kernel /= kernel.sum()
    return fftconvolve(y, kernel, mode="same")


def plot_ring_mode_lorentzian():
    thz_to_cminv = 33.35641
    freq_dict, dos_dict = {}, {}

    for raw_key, st_key in MODELS:
        pfile = DATA_DIR / "T03_phonons" / f"LTA_RFO_phonopy_1x1x1_pdos_{raw_key}.dat"
        pdata = np.loadtxt(pfile, comments="#")
        pf_thz = pdata[:, 0]
        pf_cm = pf_thz * thz_to_cminv
        ptot = (pdata[:, 1] + pdata[:, 2]) / parse_primitive_atoms(pfile, pf_thz, pdata[:, 1] + pdata[:, 2])
        pmask = (pf_cm >= 200.0) & (pf_cm <= 600.0)
        freq_dict[raw_key] = pf_cm[pmask]
        dos_dict[raw_key] = ptot[pmask]

    grid_cm = np.linspace(200.0, 600.0, 1000)
    with open(DATA_DIR / "T03_phonons" / "T03_phonons_lorentzian_200_600.tsv", "w") as f:
        f.write("Frequency_cm1\t" + "\t".join(m for m, _ in MODELS) + "\n")
        for freq in grid_cm:
            f.write(f"{freq:.2f}\t" + "\t".join(f"{np.interp(freq, freq_dict[m], dos_dict[m]):.6e}" for m, _ in MODELS) + "\n")

    global_max = max(float(d.max()) for d in dos_dict.values())
    fig, axes = plt.subplots(3, 1, figsize=(st.W_ESI, 4.8), sharex=True, sharey=True)
    for idx, (ax, (raw_key, st_key)) in enumerate(zip(axes, MODELS)):
        f_vec = freq_dict[raw_key]
        dos = dos_dict[raw_key]
        for i, p in enumerate(EXP_PEAKS):
            ax.axvline(p, color="0.35", ls="--", lw=0.9, label="Exp. peaks" if (i == 0 and idx == 0) else None, zorder=0)
        col = st.MODELS[st_key]["color"]
        lbl = st.MODELS[st_key]["label"]
        ax.fill_between(f_vec, 0, dos, color=col, alpha=0.20, zorder=1)
        ax.plot(f_vec, dos, color=col, lw=1.3, label=lbl, zorder=3)
        ax.set_ylabel(f"{lbl}\nDOS (atom$^{{-1}}$ THz$^{{-1}}$)")
        ax.set_xlim(200, 600)
        ax.set_ylim(0, global_max * 1.24)
        st.panel_label(ax, "abc"[idx], x=-0.18, y=0.98)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=6.2)

    axes[-1].set_xlabel(r"wavenumber (cm$^{-1}$)")
    st.save(fig, str(FIGURES_DIR / "T_03_LTA_phonons_lorentzian"))
    plt.close(fig)
    print("Saved T_03_LTA_phonons_lorentzian.{pdf,png}")


def plot_full_pdos():
    thz_to_cminv = 33.35641
    pdos_data = {}
    global_max = 0.0

    for raw_key, st_key in MODELS:
        pfile = DATA_DIR / "T03_phonons" / f"LTA_RFO_phonopy_1x1x1_pdos_{raw_key}.dat"
        data = np.loadtxt(pfile, comments="#")
        freq_thz = data[:, 0]
        freq_cm = freq_thz * thz_to_cminv
        o_raw = data[:, 1]
        si_raw = data[:, 2]
        n_prim = parse_primitive_atoms(pfile, freq_thz, o_raw + si_raw)
        o_dos = o_raw / n_prim
        si_dos = si_raw / n_prim
        tot_dos = o_dos + si_dos
        mask = (freq_cm >= 0.0) & (freq_cm <= 1320.0)
        pdos_data[raw_key] = (freq_cm[mask], tot_dos[mask], o_dos[mask], si_dos[mask])
        global_max = max(global_max, float(tot_dos[mask].max()))

    palettes = {
        "dp":   {"total": "#08306b", "o": "#1f77b4", "si": "#6baed6"},
        "sio2": {"total": "#8c2d04", "o": "#ff7f0e", "si": "#fdae6b"},
        "mp0":  {"total": "#00441b", "o": "#2ca02c", "si": "#74c476"},
    }

    fig, axes = plt.subplots(3, 1, figsize=(st.W_ESI, 4.8), sharex=True, sharey=True)
    for idx, (ax, (raw_key, st_key)) in enumerate(zip(axes, MODELS)):
        f_cm, tot, o_d, si_d = pdos_data[raw_key]
        lbl = st.MODELS[st_key]["label"]
        pal = palettes[st_key]
        ax.axvspan(200, 600, color="0.93", zorder=0)
        for i, p in enumerate(EXP_PEAKS):
            ax.axvline(p, color="0.35", ls="--", lw=0.75, alpha=0.85, label="Exp. peaks" if (i == 0 and idx == 0) else None, zorder=1)
        if idx == 0:
            ax.text(400, global_max * 1.12, r"200–600 cm$^{-1}$", ha="center", va="top", fontsize=6.2, color="0.35", bbox=dict(facecolor="0.93", edgecolor="none", pad=1.2), zorder=5)
        ax.plot(f_cm, tot, color=pal["total"], lw=1.1, ls="-", label="Total", zorder=4)
        ax.plot(f_cm, o_d, color=pal["o"], lw=1.0, ls="-", label="O PDOS", zorder=3)
        ax.fill_between(f_cm, 0, o_d, color=pal["o"], alpha=0.22, zorder=3)
        ax.plot(f_cm, si_d, color=pal["si"], lw=1.0, ls="--", label="Si PDOS", zorder=2)
        ax.fill_between(f_cm, 0, si_d, color=pal["si"], alpha=0.28, zorder=2)
        ax.set_ylabel(f"{lbl}\nDOS (atom$^{{-1}}$ THz$^{{-1}}$)")
        ax.set_xlim(0, 1320)
        ax.set_ylim(0, global_max * 1.18)
        st.panel_label(ax, "abc"[idx], x=-0.10, y=0.98)
        ax.legend(loc="upper right", ncol=4 if idx == 0 else 3, fontsize=5.8, handlelength=1.3, columnspacing=0.8)

    axes[-1].set_xlabel(r"wavenumber (cm$^{-1}$)")
    st.save(fig, str(FIGURES_DIR / "T_03_LTA_phonons_pdos_full"))
    plt.close(fig)
    print("Saved T_03_LTA_phonons_pdos_full.{pdf,png}")


def main():
    st.use_esi()
    plot_ring_mode_lorentzian()
    plot_full_pdos()


if __name__ == "__main__":
    main()
