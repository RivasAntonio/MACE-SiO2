#!/usr/bin/env python3
"""
Plot compendium chemical bonding geometry, framework density, ring-size trends,
and the 2x2 Si-O bond length & O-Si-O / Si-O-Si angle analysis figures
using mace_sio2_style.
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

import mace_sio2_style as st
from drive_paths import DATA_DIR, FIGURES_DIR

COMP_DIR = DATA_DIR / "T00_compendium_728"
MODELS = [("MACE-SiO2", "sio2"), ("MACE-m0", "mp0"), ("DeepMD", "dp")]


def plot_sio_and_osio_2x2(df: pd.DataFrame, df_geom: pd.DataFrame):
    """Generate T_10_sio_bond_length_analysis and T_10_osio_angle_analysis (2x2)."""
    norm = mcolors.Normalize(vmin=-0.4, vmax=1.5)
    cmap = plt.colormaps["coolwarm"]
    col_sio2 = st.MODELS["sio2"]["color"]

    # 1. T_10_sio_bond_length_analysis
    fig, axes = plt.subplots(2, 2, figsize=(st.W_ESI, 4.8))
    x, y = df["DFT_d_SiO_ang"], df["MACE-SiO2_d_SiO_ang"]
    mn, mx = min(x.min(), y.min()) - 0.002, max(x.max(), y.max()) + 0.002
    mae_mA = float(np.mean(np.abs(y - x)) * 1000.0)
    rmse_mA = float(np.sqrt(np.mean((y - x) ** 2)) * 1000.0)
    r2 = 1.0 - float(np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2))

    ax = axes[0, 0]
    ax.plot([mn, mx], [mn, mx], "k--", lw=0.9)
    sc = ax.scatter(x, y, c=df["Pressure_GPa"], cmap=cmap, norm=norm, s=12, edgecolors="black", linewidths=0.25, alpha=0.85)
    fig.colorbar(sc, ax=ax, label="pressure (GPa)")
    ax.text(0.05, 0.94, f"MAE: {mae_mA:.2f} m$\\mathrm{{\\AA}}$\nRMSE: {rmse_mA:.2f} m$\\mathrm{{\\AA}}$\n$R^2$: {r2:.4f}", transform=ax.transAxes, va="top", fontsize=6.0)
    ax.set_xlabel(r"DFT $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"MACE-SiO$_2$ $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax.set_xlim(mn, mx)
    ax.set_ylim(mn, mx)

    ax = axes[0, 1]
    ps = [-0.4, -0.2, 0.0, 1.0, 1.5]
    dft_m = [df[df["Pressure_GPa"] == p]["DFT_d_SiO_ang"].mean() for p in ps]
    dft_s = [df[df["Pressure_GPa"] == p]["DFT_d_SiO_ang"].std() for p in ps]
    mac_m = [df[df["Pressure_GPa"] == p]["MACE-SiO2_d_SiO_ang"].mean() for p in ps]
    mac_s = [df[df["Pressure_GPa"] == p]["MACE-SiO2_d_SiO_ang"].std() for p in ps]
    ax.errorbar(ps, dft_m, yerr=dft_s, fmt="o", color="black", mfc="white", mec="black", mew=0.8, ms=4.5, capsize=2, label=st.MODELS["dft"]["label"])
    ax.errorbar(ps, mac_m, yerr=mac_s, fmt="o--", color=col_sio2, mfc=col_sio2, mec="white", mew=0.8, ms=4.5, lw=1.2, capsize=2, label=st.MODELS["sio2"]["label"])
    ax.set_xlabel("pressure (GPa)")
    ax.set_ylabel(r"$\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax.legend(fontsize=6.2)

    ax = axes[1, 0]
    sub_df = df_geom.dropna(subset=["Largest_Free_Sphere_Df_ang"])
    ax.scatter(sub_df["Largest_Free_Sphere_Df_ang"], sub_df["DFT_d_SiO_ang"], color="black", facecolors="none", s=12, lw=0.6, label=st.MODELS["dft"]["label"])
    ax.scatter(sub_df["Largest_Free_Sphere_Df_ang"], sub_df["MACE-SiO2_d_SiO_ang"], color=col_sio2, s=12, alpha=0.65, edgecolors="white", linewidths=0.25, label=st.MODELS["sio2"]["label"])
    ax.set_xlabel(r"largest free sphere $D_f$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax.legend(fontsize=6.2)

    ax = axes[1, 1]
    ax.axhline(0.0, color="0.4", ls="--", lw=0.8)
    ax.scatter(df["MACE-SiO2_abs_dE_meV"], (y - x) * 1000.0, c=df["Pressure_GPa"], cmap=cmap, norm=norm, s=12, edgecolors="black", linewidths=0.25, alpha=0.85)
    ax.set_xlabel(r"$|\Delta E|$ (meV/atom)")
    ax.set_ylabel(r"$\Delta d_{\mathrm{Si-O}}$ (m$\mathrm{\AA}$)")

    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])
    st.save(fig, str(FIGURES_DIR / "T_10_sio_bond_length_analysis"))
    plt.close(fig)

    # 2. T_10_osio_angle_analysis
    fig, axes = plt.subplots(2, 2, figsize=(st.W_ESI, 4.8))
    ax = axes[0, 0]
    xt, yt = df["DFT_O_Si_O_deg"], df["MACE-SiO2_O_Si_O_deg"]
    ax.plot([109.3, 109.6], [109.3, 109.6], "k--", lw=0.9)
    sc1 = ax.scatter(xt, yt, c=df["Pressure_GPa"], cmap=cmap, norm=norm, s=12, edgecolors="black", linewidths=0.25, alpha=0.85)
    fig.colorbar(sc1, ax=ax, label="pressure (GPa)")
    ax.text(0.05, 0.94, f"MAE: {np.mean(np.abs(yt - xt)):.3f}$^\\circ$\nRMSE: {np.sqrt(np.mean((yt - xt)**2)):.3f}$^\\circ$", transform=ax.transAxes, va="top", fontsize=6.0)
    ax.set_xlabel(r"DFT $\langle \theta_{\mathrm{O-Si-O}} \rangle$ ($^\circ$)")
    ax.set_ylabel(r"MACE-SiO$_2$ $\langle \theta_{\mathrm{O-Si-O}} \rangle$ ($^\circ$)")
    ax.set_xlim(109.3, 109.6)
    ax.set_ylim(109.3, 109.6)

    ax = axes[0, 1]
    xh, yh = df["DFT_Si_O_Si_deg"], df["MACE-SiO2_Si_O_Si_deg"]
    ax.plot([120, 175], [120, 175], "k--", lw=0.9)
    sc2 = ax.scatter(xh, yh, c=df["Pressure_GPa"], cmap=cmap, norm=norm, s=12, edgecolors="black", linewidths=0.25, alpha=0.85)
    fig.colorbar(sc2, ax=ax, label="pressure (GPa)")
    r2_h = 1.0 - float(np.sum((yh - xh) ** 2) / np.sum((xh - xh.mean()) ** 2))
    ax.text(0.05, 0.94, f"MAE: {np.mean(np.abs(yh - xh)):.2f}$^\\circ$\nRMSE: {np.sqrt(np.mean((yh - xh)**2)):.2f}$^\\circ$\n$R^2$: {r2_h:.4f}", transform=ax.transAxes, va="top", fontsize=6.0)
    ax.set_xlabel(r"DFT $\langle \theta_{\mathrm{Si-O-Si}} \rangle$ ($^\circ$)")
    ax.set_ylabel(r"MACE-SiO$_2$ $\langle \theta_{\mathrm{Si-O-Si}} \rangle$ ($^\circ$)")
    ax.set_xlim(120, 175)
    ax.set_ylim(120, 175)

    ax = axes[1, 0]
    ax.hist(yt - xt, bins=30, color="#2ca02c", alpha=0.7, edgecolor="white", lw=0.4, label=r"$\Delta \theta_{\mathrm{O-Si-O}}$")
    ax.hist(yh - xh, bins=30, color=col_sio2, alpha=0.7, edgecolor="white", lw=0.4, label=r"$\Delta \theta_{\mathrm{Si-O-Si}}$")
    ax.axvline(0.0, color="black", ls="--", lw=0.8)
    ax.set_xlabel(r"$\Delta \theta = \theta_{\mathrm{MACE}} - \theta_{\mathrm{DFT}}$ ($^\circ$)")
    ax.set_ylabel("count")
    ax.legend(fontsize=6.2)

    ax = axes[1, 1]
    ax.scatter(sub_df["Largest_Free_Sphere_Df_ang"], sub_df["DFT_Si_O_Si_deg"], color="black", facecolors="none", s=12, lw=0.6, label=st.MODELS["dft"]["label"])
    ax.scatter(sub_df["Largest_Free_Sphere_Df_ang"], sub_df["MACE-SiO2_Si_O_Si_deg"], color=col_sio2, s=12, alpha=0.65, edgecolors="white", linewidths=0.25, label=st.MODELS["sio2"]["label"])
    ax.set_xlabel(r"largest free sphere $D_f$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$\langle \theta_{\mathrm{Si-O-Si}} \rangle$ ($^\circ$)")
    ax.legend(fontsize=6.2)

    for idx, ax in enumerate(axes.flat):
        st.panel_label(ax, "abcd"[idx])
    st.save(fig, str(FIGURES_DIR / "T_10_osio_angle_analysis"))
    plt.close(fig)


def main():
    st.use_esi()
    df = pd.read_csv(COMP_DIR / "T10_3model_geometry_and_rings_summary.tsv", sep="\t")
    df_iza = pd.read_csv(COMP_DIR / "iza_zeolite_pore_descriptors.tsv", sep="\t")
    df_geom = pd.merge(df, df_iza, on="Topology", how="left")

    plot_sio_and_osio_2x2(df, df_geom)

    # 1. Bond Angles Parity (1x2)
    fig, axes = plt.subplots(1, 2, figsize=(st.W_ESI, 2.8))
    for idx, (ax, dft_c, suf, ylab, pad) in enumerate([
        (axes[0], "DFT_O_Si_O_deg", "_O_Si_O_deg", r"$\langle\theta_{\mathrm{O-Si-O}}\rangle$ ($^\circ$)", 0.2),
        (axes[1], "DFT_Si_O_Si_deg", "_Si_O_Si_deg", r"$\langle\theta_{\mathrm{Si-O-Si}}\rangle$ ($^\circ$)", 1.5),
    ]):
        mn = min(df[dft_c].min(), min(df[f"{rk}{suf}"].min() for rk, _ in MODELS)) - pad
        mx = max(df[dft_c].max(), max(df[f"{rk}{suf}"].max() for rk, _ in MODELS)) + pad
        ax.plot([mn, mx], [mn, mx], "k--", lw=0.9)
        for raw_key, st_key in MODELS:
            mae = float(np.mean(np.abs(df[f"{raw_key}{suf}"] - df[dft_c])))
            ax.scatter(df[dft_c], df[f"{raw_key}{suf}"], color=st.MODELS[st_key]["color"], marker=st.MODELS[st_key]["marker"],
                       s=10, alpha=0.65, edgecolors="none", label=f"{st.MODELS[st_key]['label']} ({mae:.2f}°)")
        ax.set_xlabel(f"DFT {ylab}")
        ax.set_ylabel(f"MLFF {ylab}")
        ax.set_xlim(mn, mx)
        ax.set_ylim(mn, mx)
        ax.legend(loc="upper left", fontsize=5.8)
        st.panel_label(ax, "ab"[idx])
    st.save(fig, str(FIGURES_DIR / "T10_bond_angles_dft_vs_models"))
    plt.close(fig)

    # 2. Bond Lengths & Pressure Response (1x2)
    fig, axes = plt.subplots(1, 2, figsize=(st.W_ESI, 2.8))
    ax_d1, ax_d2 = axes[0], axes[1]
    mn = min(df["DFT_d_SiO_ang"].min(), min(df[f"{rk}_d_SiO_ang"].min() for rk, _ in MODELS)) - 0.005
    mx = max(df["DFT_d_SiO_ang"].max(), max(df[f"{rk}_d_SiO_ang"].max() for rk, _ in MODELS)) + 0.005
    ax_d1.plot([mn, mx], [mn, mx], "k--", lw=0.9)
    for raw_key, st_key in MODELS:
        mae = float(np.mean(np.abs(df[f"{raw_key}_d_SiO_ang"] - df["DFT_d_SiO_ang"])) * 1000.0)
        ax_d1.scatter(df["DFT_d_SiO_ang"], df[f"{raw_key}_d_SiO_ang"], color=st.MODELS[st_key]["color"], marker=st.MODELS[st_key]["marker"],
                      s=10, alpha=0.65, edgecolors="none", label=f"{st.MODELS[st_key]['label']} ({mae:.1f} mÅ)")
    ax_d1.set_xlabel(r"DFT $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax_d1.set_ylabel(r"MLFF $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax_d1.set_xlim(mn, mx)
    ax_d1.set_ylim(mn, mx)
    ax_d1.legend(loc="upper left", fontsize=5.8)

    ps = [-0.4, -0.2, 0.0, 1.0, 1.5]
    dft_mean_p = [df[df["Pressure_GPa"] == p]["DFT_d_SiO_ang"].mean() for p in ps]
    st.series(ax_d2, ps, dft_mean_p, "dft", line=True)
    for raw_key, st_key in MODELS:
        st.series(ax_d2, ps, [df[df["Pressure_GPa"] == p][f"{raw_key}_d_SiO_ang"].mean() for p in ps], st_key, line=True)
    ax_d2.set_xlabel("pressure (GPa)")
    ax_d2.set_ylabel(r"mean $\langle d_{\mathrm{Si-O}} \rangle$ ($\mathrm{\AA}$)")
    ax_d2.legend(loc="upper right", fontsize=5.8)
    for idx, ax in enumerate(axes):
        st.panel_label(ax, "ab"[idx])
    st.save(fig, str(FIGURES_DIR / "T10_bond_lengths_and_pressure_response"))
    plt.close(fig)

    # 3. Framework Density 3-Panel
    fig, axes = plt.subplots(1, 3, figsize=(st.W_ESI, 2.6))
    norm = mcolors.Normalize(vmin=0.0, vmax=15.0)
    cmap = plt.colormaps["RdYlGn_r"]
    fd_min, fd_max = df["DFT_FD"].min() - 0.5, df["DFT_FD"].max() + 0.5
    sc = None
    for idx, (ax, (raw_key, st_key)) in enumerate(zip(axes, MODELS)):
        x_fd, y_fd, err_meV = df["DFT_FD"], df[f"{raw_key}_FD"], df[f"{raw_key}_abs_dE_meV"]
        ax.plot([fd_min, fd_max], [fd_min, fd_max], "k-", lw=0.9, zorder=2)
        sc = ax.scatter(x_fd, y_fd, c=err_meV, cmap=cmap, norm=norm, s=12, edgecolors="black", linewidths=0.25, alpha=0.85, zorder=3)
        mae_fd = float(np.mean(np.abs(y_fd - x_fd)))
        r2_fd = 1.0 - float(np.sum((y_fd - x_fd) ** 2) / np.sum((x_fd - x_fd.mean()) ** 2))
        disp = st.MODELS[st_key]["label"]
        ax.text(0.05, 0.94, f"{disp}\nMAE: {mae_fd:.3f}\n$R^2$: {r2_fd:.4f}", transform=ax.transAxes, va="top", fontsize=6.0)
        ax.set_xlabel(r"DFT FD (T/1000 $\mathrm{\AA}^3$)")
        ax.set_ylabel(f"{disp} FD" if idx == 0 else "")
        ax.set_xlim(fd_min, fd_max)
        ax.set_ylim(fd_min, fd_max)
        ax.set_aspect("equal", "box")
        st.panel_label(ax, "abc"[idx])
    fig.colorbar(sc, ax=axes, shrink=0.82, pad=0.02, label=r"$|\Delta E|$ (meV/atom)")
    st.save(fig, str(FIGURES_DIR / "T10_framework_density_3panel_comparison"))
    plt.close(fig)

    # 4. Ring Size vs Energy Error (1x5 matplotlib instead of oversized seaborn relplot)
    fig, axes = plt.subplots(1, 5, figsize=(st.W_ESI, 2.4), sharey=True)
    for idx, (ax, p) in enumerate(zip(axes, ps)):
        sub_p = df[df["Pressure_GPa"] == p]
        for raw_key, st_key in MODELS:
            col = st.MODELS[st_key]["color"]
            disp = st.MODELS[st_key]["label"]
            ax.scatter(sub_p["Biggest_Essential_Ring"], sub_p[f"{raw_key}_abs_dE_meV"], color=col, s=8, alpha=0.45, edgecolors="none")
            binned = sub_p.groupby("Biggest_Essential_Ring")[f"{raw_key}_abs_dE_meV"].mean()
            ax.plot(binned.index, binned.values, color=col, lw=1.2, label=disp if idx == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks([6, 10, 14, 18])
        ax.set_xlabel(f"ring ($P={p:+.1f}$)")
        ax.set_ylabel(r"$|\Delta E|$ (meV/atom)" if idx == 0 else "")
        ax.grid(color="0.9", lw=0.4)
        st.panel_label(ax, "abcde"[idx])
    st.legend_top(fig, axes, ["sio2", "mp0", "dp"])
    st.save(fig, str(FIGURES_DIR / "T10_ring_size_vs_energy_error_violin"))
    plt.close(fig)
    print("Saved T_10_{sio_bond_length,osio_angle}_analysis and T10_compendium_geometry figures.{pdf,png}")


if __name__ == "__main__":
    main()
