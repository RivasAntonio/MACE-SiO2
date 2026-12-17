#!/usr/bin/env python3
"""
Generate Table-of-Contents (TOC / Graphical Abstract) figure for MACE-SiO2:
  TOC_MACE_SiO2.{png,pdf} (6.5 x 3.5 in, 8.25 x 4.45 cm ACS/RSC aspect ratio, 600 DPI).

Combines:
  1. Detailed (P, T) + stress sampling protocol (EOS relaxations, NVT ramps, NPT MD).
  2. Collective phase transition in unseen PWN (vibrancy-enhanced VMD polyhedra, 0 -> 2 GPa).
  3. Predictive NLC in unseen JU-87 (vibrancy-enhanced F07_JU87_structure_and_nlc side panel).
"""

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

from drive_paths import DATA_DIR, FIGURES_DIR

VMD_DIR = DATA_DIR / "toc_assets"
SUBPLOT_DIR = DATA_DIR / "toc_assets"

ORANGE = "#ff7f0e"
ORANGE_DARK = "#b85000"
ORANGE_SOFT = "#fff4e6"

TEAL = "#0f766e"
TEAL_SOFT = "#f0fdfa"
TEAL_PILL = "#ccfbf1"

CRIMSON = "#c0392b"
CRIMSON_DARK = "#991b1b"
CRIMSON_SOFT = "#fef2f2"

SLATE = "#2b3642"
BG_CARD = "#ffffff"


def load_autocrop(path: Path, white_thresh: int = 248, pad: int = 8) -> np.ndarray:
    """Load PNG and tightly crop near-white outer margins."""
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    mask = (alpha > 10) & (np.min(rgb, axis=2) < white_thresh)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return arr
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def enhance_vibrancy(arr: np.ndarray, color_factor: float = 1.40, contrast_factor: float = 1.12) -> np.ndarray:
    """Boost color saturation and contrast while keeping near-white backgrounds pure white."""
    rgb_img = Image.fromarray(arr[:, :, :3])
    rgb_img = ImageEnhance.Color(rgb_img).enhance(color_factor)
    rgb_img = ImageEnhance.Contrast(rgb_img).enhance(contrast_factor)
    out = arr.copy()
    new_rgb = np.array(rgb_img)
    white_mask = np.min(arr[:, :, :3], axis=2) >= 248
    new_rgb[white_mask] = 255
    out[:, :, :3] = new_rgb
    return out


def add_card(ax, x, y, w, h, facecolor=BG_CARD, edgecolor="#cbd5e1", lw=1.2, zorder=1):
    patch = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_pill(ax, x, y, w, h, facecolor, text, fontsize=8.0, textcolor="white",
             rounding=0.018, bold=True, zorder=4):
    pill = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor="none", zorder=zorder - 1,
    )
    ax.add_patch(pill)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color=textcolor, zorder=zorder,
    )


def main():
    pwn_0 = enhance_vibrancy(load_autocrop(VMD_DIR / "vmd_PWN_0GPa.png"), color_factor=1.50, contrast_factor=1.15)
    pwn_2 = enhance_vibrancy(load_autocrop(VMD_DIR / "vmd_PWN_2GPa.png"), color_factor=1.50, contrast_factor=1.15)
    ju87_raw = load_autocrop(SUBPLOT_DIR / "F07_sub_JU87_side_NLC.png")
    ju87_raw = ju87_raw[: int(ju87_raw.shape[0] * 0.90), :, :]
    ju87_side = enhance_vibrancy(ju87_raw, color_factor=1.35, contrast_factor=1.10)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(6.5, 3.5), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    card_y, card_h = 0.050, 0.900
    c1_x, c1_w = 0.016, 0.308
    c2_x, c2_w = 0.352, 0.304
    c3_x, c3_w = 0.684, 0.300

    add_card(ax, c1_x, card_y, c1_w, card_h, edgecolor=ORANGE, lw=1.4)
    add_card(ax, c2_x, card_y, c2_w, card_h, edgecolor=TEAL, lw=1.4)
    add_card(ax, c3_x, card_y, c3_w, card_h, edgecolor=CRIMSON, lw=1.4)

   
    # ------------------------------------------------------------------
    # CARD 1: MACE-SiO2 Pressure-Sampled Fine-Tuning Protocol
    # ------------------------------------------------------------------
    add_pill(
        ax, c1_x + 0.018, 0.838, c1_w - 0.036, 0.088, ORANGE,
        r"$\mathbf{MACE\text{-}SiO_2}$ ($\mathrm{r^2SCAN+rVV10}$)", fontsize=7.8,
    )

    ax_pt = fig.add_axes([c1_x + 0.068, 0.355, c1_w - 0.092, 0.425])
    ax_pt.set_facecolor("#fffaf4")

    # 2D P-T envelope
    rect_mace = mpatches.Rectangle(
        (-0.4, 300), 1.9, 1200,
        facecolor=ORANGE, alpha=0.16, edgecolor=ORANGE, lw=1.1, zorder=1,
    )
    ax_pt.add_patch(rect_mace)

    p_targets = np.array([-0.4, -0.2, 0.0, 1.0, 1.5])
    # NVT fixed-cell ramps (300 -> 1500 K)
    for p_val in p_targets:
        ax_pt.annotate(
            "", xy=(p_val, 1485), xytext=(p_val, 315),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.22",
                            color=ORANGE, lw=1.2, alpha=0.85),
            zorder=2,
        )
    # 0 K / EOS relaxations
    ax_pt.plot(p_targets, np.full_like(p_targets, 0.0), "o",
               color="#7c2d12", markersize=4.2, markeredgecolor="black",
               markeredgewidth=0.5, zorder=4)
    # NPT MD runs (450 K all; 1000 K flexible subset)
    ax_pt.plot(p_targets, np.full_like(p_targets, 450.0), "D",
               color="#e03131", markersize=4.0, markeredgecolor="black",
               markeredgewidth=0.5, zorder=5)
    ax_pt.plot(p_targets, np.full_like(p_targets, 1000.0), "D",
               color="#e03131", markersize=4.0,
               markeredgecolor="black", markeredgewidth=0.7, zorder=5)

    # Compact 3-item legend above/inside top of ax_pt
    h_eos = plt.Line2D([], [], linestyle="none", marker="o", color="#7c2d12",
                       markersize=3.8, label="Relaxation")
    h_nvt = plt.Line2D([], [], linestyle="-", color=ORANGE, lw=1.3, label="NVT ramp")
    h_npt = plt.Line2D([], [], linestyle="none", marker="D", color="#e03131",
                       markersize=3.6, label="NPT")
    ax_pt.legend(
        handles=[h_eos, h_nvt, h_npt], loc="upper center", bbox_to_anchor=(0.50, 1.15),
        ncol=3, fontsize=5.6, frameon=False, handletextpad=0.25, columnspacing=0.65,
    )

    ax_pt.set_xlim(-0.62, 1.72)
    ax_pt.set_ylim(-60, 1620)
    ax_pt.set_xticks([-0.4, 0.0, 1.5])
    ax_pt.set_xticklabels(["-0.4", "0", "1.5"], fontsize=6.4)
    ax_pt.set_yticks([0, 500, 1000, 1500])
    ax_pt.set_yticklabels(["0", "500", "1000", "1500"], fontsize=6.4)
    ax_pt.set_xlabel("P (GPa)", fontsize=6.9, labelpad=1.0)
    ax_pt.set_ylabel("T (K)", fontsize=6.9, labelpad=1.0)
    for sp in ax_pt.spines.values():
        sp.set_linewidth(0.75)
        sp.set_color(SLATE)
    ax_pt.tick_params(length=2.4, width=0.75, pad=1.2)

    ax.text(
        c1_x + c1_w / 2, 0.205,
        "31 frameworks · 26.5k frames\nenergies, forces & stresses",
        ha="center", va="center", fontsize=6.5, color=SLATE, linespacing=1.22,
    )
    add_pill(
        ax, c1_x + 0.016, 0.068, c1_w - 0.032, 0.080, ORANGE_SOFT,
        "1.0 meV/atom across 199 zeolites", fontsize=6.9, textcolor=ORANGE_DARK, rounding=0.014,
    )

    # ------------------------------------------------------------------
    # CARD 2: Collective Phase Transitions (Unseen PWN — Teal theme)
    # ------------------------------------------------------------------
    add_pill(
        ax, c2_x + 0.018, 0.838, c2_w - 0.036, 0.088, TEAL,
        "Phase Transition", fontsize=8.3,
    )
    ax.text(c2_x + c2_w / 2, 0.798, "unseen PWN (8MR)",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color=TEAL)

    ax_p0 = fig.add_axes([c2_x + 0.010, 0.315, 0.120, 0.42])
    ax_p0.imshow(pwn_0)
    ax_p0.axis("off")

    ax_p2 = fig.add_axes([c2_x + c2_w - 0.130, 0.315, 0.120, 0.42])
    ax_p2.imshow(pwn_2)
    ax_p2.axis("off")

    ax.annotate(
        "", xy=(c2_x + c2_w * 0.562, 0.525), xytext=(c2_x + c2_w * 0.438, 0.525),
        arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.35", color=ORANGE, lw=2.2),
        zorder=8,
    )
    ax.text(c2_x + c2_w * 0.50, 0.585, r"$P\uparrow$",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=ORANGE)

    add_pill(ax, c2_x + 0.016, 0.240, 0.122, 0.056, TEAL_PILL,
             "0 GPa (open)", fontsize=6.2, textcolor=TEAL, rounding=0.012)
    add_pill(ax, c2_x + c2_w - 0.144, 0.240, 0.128, 0.056, "#ffedd5",
             "2 GPa (collapsed)", fontsize=6.2, textcolor="#c2410c", rounding=0.012)

    add_pill(
        ax, c2_x + 0.016, 0.068, c2_w - 0.032, 0.112, TEAL_SOFT,
        r"$\Delta H$ MAE: 0.3–0.8 meV/atom" + "\n(RHO & PWN)",
        fontsize=6.8, textcolor=TEAL, rounding=0.014,
    )

    # ------------------------------------------------------------------
    # CARD 3: Predictive NLC Discovery (Unseen JU-87 — Crimson/Blue theme)
    # ------------------------------------------------------------------
    add_pill(
        ax, c3_x + 0.018, 0.838, c3_w - 0.036, 0.088, CRIMSON,
        "Anomalous Mechanics", fontsize=8.3,
    )
    ax.text(c3_x + c3_w / 2, 0.798, "unseen JU-87 (18MR/3MR)",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color=CRIMSON_DARK)

    ax_ju = fig.add_axes([c3_x + 0.012, 0.295, c3_w - 0.024, 0.485])
    ax_ju.imshow(ju87_side)
    ax_ju.axis("off")

    ax_ju.text(0.040, 0.5, r"$P\uparrow$", transform=ax_ju.transAxes, ha="center", va="bottom",
               fontsize=7.4, fontweight="bold", color=SLATE, zorder=10)
    ax_ju.text(0.960, 0.52, r"$P\uparrow$", transform=ax_ju.transAxes, ha="center", va="bottom",
               fontsize=7.4, fontweight="bold", color=SLATE, zorder=10)

    add_pill(
        ax, c3_x + 0.024, 0.240, c3_w - 0.048, 0.056, "#dbeafe",
        r"Compression from $-0.4 \to 1.5$ GPa", fontsize=6.1, textcolor="#1e3a8a", rounding=0.012,
    )

    add_pill(
        ax, c3_x + 0.016, 0.068, c3_w - 0.032, 0.112, CRIMSON_SOFT,
        r"NLC $\Delta c/c_0$: +0.56%" + "\n(DFT: +0.58%)",
        fontsize=6.9, textcolor=CRIMSON_DARK, rounding=0.014,
    )

    out_base = FIGURES_DIR / "TOC_MACE_SiO2"
    fig.savefig(str(out_base) + ".pdf")
    fig.savefig(str(out_base) + ".png", dpi=600)
    plt.close(fig)
    print(f"Saved {out_base}.{{pdf,png}}")


if __name__ == "__main__":
    main()
