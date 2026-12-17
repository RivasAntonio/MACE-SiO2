"""Figure 1 of the dataset-rationale note: why a chemically curated, pressure-extended data set.
Inputs (all produced by the scripts in this folder): env_pca.pkl (or env_pca_slim.pkl), motif_summary.pkl, panel_d_v0.json.
"""
import pickle, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde

C_OURS, C_SZ, C_MP, C_IZA, C_IZA_PTS = '#ff7f0e', '#1f77b4', '#2ca02c', '#9a9a9a', '#000000'
INK, MUTED = '#222222', '#666666'
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.edgecolor': '#444444', 'legend.fontsize': 6, 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42})

import os
import sys
from pathlib import Path
_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, FIGURES_DIR
_F01_DATA = DATA_DIR / 'F01_dataset_rationale'
# env_pca_slim.pkl: env_pca.pkl without the SOAP vectors (X), enough for this figure (made by slim_env_pca.py)
ep = pickle.load(open(str(_F01_DATA / 'env_pca_slim.pkl') if (_F01_DATA / 'env_pca_slim.pkl').exists() else str(_F01_DATA / 'env_pca.pkl'), 'rb'))
E = ep['E']; thr = ep['thr']; d_all = ep['d_all']
ms = pickle.load(open(_F01_DATA / 'motif_summary.pkl', 'rb'))
rng = np.random.default_rng(1)
import sys
NOF = '--with-f' not in sys.argv      # five-panel version without (f), for main.tex (the comparison of models is in the benchmark)

fig = plt.figure(figsize=(7.0, 6.6))
if NOF:
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1.08, 1.0],
                  hspace=0.38, wspace=0.52, left=0.075, right=0.985, top=0.915, bottom=0.09)
    POS = dict(a=gs[0, 0:2], b=gs[0, 2], c=gs[1, 0], d=gs[1, 1:3])
else:
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1.0, 1.0, 1.0, 1.0], height_ratios=[1.12, 1.0],
                  hspace=0.52, wspace=0.62, left=0.075, right=0.99, top=0.90, bottom=0.11)
    POS = dict(a=gs[0, 0:2], b=gs[0, 2], c=gs[0, 3], d=gs[1, 0], e=gs[1, 1], f=gs[1, 2:4])

# ---------------- (a) local-environment map ----------------
axa = fig.add_subplot(POS['a'])
Yi, Yo, Ys, Ym = (E[k]['Y'][:, :2] for k in ('iza', 'ours', 'sizeo22', 'matpes'))
axa.scatter(Yi[:, 0], Yi[:, 1], s=3.2, c=C_IZA_PTS, alpha=0.55, lw=0, label='IZA silicate T sites (static)', zorder=1)
# Si-ZEO22: KDE contours enclosing 50 / 90 / 99 % of the environments
sub = Ys[rng.choice(len(Ys), 4000, replace=False)]
kde = gaussian_kde(sub.T, bw_method=0.18)
xg = np.linspace(-0.36, 0.42, 220); yg = np.linspace(-0.24, 0.24, 160)
XX, YY = np.meshgrid(xg, yg); ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
zs = np.sort(kde(sub.T))
levels = [zs[int(0.01 * len(zs))], zs[int(0.10 * len(zs))], zs[int(0.50 * len(zs))]]
axa.contourf(XX, YY, ZZ, levels=[levels[0], ZZ.max()], colors=[C_SZ], alpha=0.10, zorder=2)
axa.contour(XX, YY, ZZ, levels=levels, colors=C_SZ, linewidths=[0.6, 0.9, 1.2], zorder=3)
so = Yo[rng.choice(len(Yo), 2500, replace=False)]
axa.scatter(so[:, 0], so[:, 1], s=2.5, c=C_OURS, alpha=0.55, lw=0, zorder=4)
axa.scatter(Ym[:, 0], Ym[:, 1], s=7, marker='^', facecolor='none', edgecolor=C_MP, lw=0.5, zorder=5)
axa.set_xlim(-0.36, 0.42); axa.set_ylim(-0.24, 0.24)
axa.set_ylabel('PC2')
axa.set_xlabel('PC1 of local SOAP (6 Å):   ← denser (more Si within 6 Å)   |   more open →')
axa.text(-0.345, -0.232, 'dense polymorphs + compressed zeolites', ha='left', va='bottom', fontsize=5.6, color=INK, bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=6)
from matplotlib.lines import Line2D
h = [Line2D([], [], ls='', marker='o', ms=3, mfc=C_IZA_PTS, mec='none', label='IZA silicates (static T sites)'),
     Line2D([], [], color=C_SZ, lw=1.0, label='Si-ZEO22 (PBE-D3BJ): 50/90/99 %'),
     Line2D([], [], ls='', marker='o', ms=3, mfc=C_OURS, mec='none', label='This work (r$^2$SCAN+rVV10)'),
     Line2D([], [], ls='', marker='^', ms=4, mfc='none', mec=C_MP, label='MatPES SiO$_2$ (foundation; our replay)')]
axa.legend(handles=h, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handletextpad=0.3, borderaxespad=0.1, columnspacing=0.8, fontsize=5.6)
axa.text(-0.08, 1.13, 'a', transform=axa.transAxes, fontweight='bold', fontsize=9)

# ---------------- (b) sampling design: target pressure vs temperature ----------------
axg = fig.add_subplot(POS['b'])
Pt = [-0.4, -0.2, 0.0, 1.0, 1.5]
for p in Pt:
    axg.plot([p, p], [300, 1500], color=C_OURS, lw=2.2, alpha=0.35, solid_capstyle='butt', zorder=1)
axg.scatter(Pt, [0]*5, s=16, marker='o', facecolor='white', edgecolor=C_OURS, lw=1.0, zorder=3, clip_on=False)
axg.scatter(Pt, [450]*5, s=16, color=C_OURS, edgecolor='white', lw=0.5, zorder=3)
axg.scatter(Pt, [1000]*5, s=16, marker='s', color=C_OURS, edgecolor='white', lw=0.5, zorder=3)
axg.plot([0.0, 0.0], [298, 1000], color=C_SZ, lw=2.2, solid_capstyle='butt', zorder=2)
axg.scatter([0.0]*3, [300, 600, 900], s=14, marker='D', color=C_SZ, edgecolor='white', lw=0.5, zorder=4)
axg.scatter([0.0], [300], s=26, marker='^', facecolor='none', edgecolor=C_MP, lw=0.9, zorder=5)
axg.set_xlim(-0.6, 1.7); axg.set_ylim(-60, 1600)
axg.set_xlabel('target pressure (GPa)'); axg.set_ylabel('temperature (K)')
axg.text(1.5, 1540, 'this work', color=C_OURS, fontsize=5.8, ha='right', va='bottom')
axg.text(0.07, 640, 'Si-ZEO22', color=C_SZ, fontsize=5.8, ha='left', va='center')
axg.text(0.07, 210, 'MatPES', color=C_MP, fontsize=5.8, ha='left', va='center')
axg.text(1.68, 60, 'relaxed', fontsize=5.0, color=MUTED, ha='right', va='bottom')
axg.text(1.68, 470, 'NPT', fontsize=5.0, color=MUTED, ha='right', va='bottom')
axg.text(1.68, 1020, 'NPT', fontsize=5.0, color=MUTED, ha='right', va='bottom')
axg.spines[['top', 'right']].set_visible(True)
axg.text(-0.45, 1.13, 'b', transform=axg.transAxes, fontweight='bold', fontsize=9)

axb = fig.add_subplot(POS['c'])
r = ms[('per_T', 'full')]
names = ['IZA\nnatural', 'Si-\nZEO22', 'this\nwork', 'MatPES\nSiO$_2$']
keys = ['U', 'sizeo22', 'ours', 'matpes']
cols = [C_IZA, C_SZ, C_OURS, C_MP]
vals = [100 * r[k]['rare'] for k in keys]
x = np.arange(4)
axb.bar(x, vals, width=0.62, color=cols, edgecolor='white', lw=0.8, zorder=2)
for xi, v, k in zip(x, vals, keys):
    axb.text(xi, v + 0.8, f'{v:.0f} %', ha='center', va='bottom', fontsize=6.5, color=INK)
ntop = ['154 top.', '185 top.', '27 top.', '151 cells']
for xi, t in zip(x, ntop):
    axb.text(xi, 1.0, t, ha='center', va='bottom', fontsize=5.3, color='white' if xi else INK, rotation=90)
axb.axhline(100 * r['U']['rare'], color=MUTED, lw=0.6, ls='--', zorder=1)
axb.set_xticks(x); axb.set_xticklabels(names, fontsize=5.3)
axb.set_ylabel('T atoms in rare ring motifs (%)')
axb.set_ylim(0, 40)
axb.spines[['top', 'right']].set_visible(True)
axb.text(-0.30 if NOF else -0.45, 1.13 if not NOF else 1.02, 'c', transform=axb.transAxes, fontweight='bold', fontsize=9)

# ---------------- (d) volume range per shared topology, relative to the DFT volume at 0 GPa ----------------
# panel_d_v0.json from panel_d_volumes.py: 2-98 % range of the volume per T atom of our configurations and of Si-ZEO22,
# relative to the r2SCAN+rVV10 relaxed volume at 0 GPa of each topology; dots: our relaxed structures (-0.4 to 1.5 GPa).
axc = fig.add_subplot(POS['d'])
rows = sorted(json.load(open(_F01_DATA / 'panel_d_v0.json')), key=lambda r: r['ours_p2'])
for i, r in enumerate(rows):
    axc.plot([r['sz_p2'], r['sz_p98']], [i + 0.18, i + 0.18], color=C_SZ, lw=1.6, solid_capstyle='round')
    axc.plot([r['ours_p2'], r['ours_p98']], [i - 0.18, i - 0.18], color=C_OURS, lw=1.6, solid_capstyle='round')
    xr = list(r['relaxed'].values())
    axc.scatter(xr, [i - 0.18] * len(xr), s=5, facecolor='white', edgecolor=C_OURS, lw=0.5, zorder=3)
axc.set_yticks(range(len(rows))); axc.set_yticklabels([r['code'] for r in rows], fontsize=4.8)
axc.set_xlabel(r'$V/V_0^\mathrm{DFT}-1$ (%)')
axc.axvline(0, color=MUTED, lw=0.5, ls=':')
axc.set_xlim(-42, 22); axc.set_ylim(-0.8, len(rows) - 0.2)
axc.spines[['top', 'right']].set_visible(True)
axc.text(0.03, 0.97, f'2--98 % range\nthis work {np.mean([r["ours_p98"]-r["ours_p2"] for r in rows]):.1f} %\nSi-ZEO22 {np.mean([r["sz_p98"]-r["sz_p2"] for r in rows]):.1f} %'.replace('--', '–'),
         transform=axc.transAxes, fontsize=5.8, va='top', color=INK)
axc.set_title('same 25 topologies', fontsize=6.5, color=MUTED, pad=2)
axc.text(-0.12 if NOF else -0.38, 1.02, 'd', transform=axc.transAxes, fontweight='bold', fontsize=9)

# ---------------- (e) novelty vs pressure (only when --with-f is passed) ----------------
if not NOF and 'e' in POS:
    axd = fig.add_subplot(POS['e'])
    P = E['ours']['P']
    bins = [(-9, -1), (-1, -0.3), (-0.3, 0.3), (0.3, 1), (1, 2), (2, 20)]
    lab = ['<−1', '−1/−0.3', '±0.3', '0.3/1', '1/2', '>2']
    fr = []; nn = []
    for lo, hi in bins:
        m = (P >= lo) & (P < hi); fr.append(100 * ((d_all > thr) & m).sum() / max(1, m.sum())); nn.append(m.sum())
    xb = np.arange(len(bins))
    axd.bar(xb, fr, width=0.66, color=C_OURS, edgecolor='white', lw=0.8, zorder=2)
    for xi, v in zip(xb, fr):
        axd.text(xi, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=6, color=INK)
    axd.axhline(100 * (d_all > thr).mean(), color=MUTED, lw=0.6, ls='--')
    axd.text(-0.45, 100 * (d_all > thr).mean() + 1.5, 'all frames', fontsize=5.8, color=MUTED, ha='left')
    axd.set_xticks(xb); axd.set_xticklabels(lab, fontsize=5.4, rotation=40, ha='right')
    axd.set_xlabel('instantaneous pressure (GPa)')
    axd.set_ylabel('our environments absent\nfrom Si-ZEO22 (%)')
    axd.set_ylim(0, 100)
    axd.spines[['top', 'right']].set_visible(True)
    axd.text(-0.50, 1.02, 'e', transform=axd.transAxes, fontweight='bold', fontsize=9)

# ---------------- (f) distance to the reference functional (compendium, energies vs quartz) ----------------
# Reads compendium_dft.csv and compendium_<model>.csv (relax_compendium.py) and, when available, pbe_band.json
# (pbe_band.py: PBE-D3(BJ) DFT vs r2SCAN+rVV10 DFT on the same states). Missing or incomplete data are flagged in red.
import csv, os, json
RED = '#d62728'
axe = None if NOF else fig.add_subplot(POS['f'])
if not NOF:
    def _load(f):
        return {(r['code'], float(r['P_GPa'])): r for r in csv.DictReader(open(f))} if os.path.exists(f) else {}
    DD = _load('compendium_dft.csv'); NTOT = sum(1 for k in DD if k[0] != 'qua')
    def _err(m):
        M = _load(f'compendium_{m}.csv'); out = []
        for k, r in M.items():
            c, P = k
            if c == 'qua' or k not in DD or ('qua', P) not in M or ('qua', P) not in DD: continue
            e = lambda x, q: float(x['E_eV']) / int(x['natoms']) - float(q['E_eV']) / int(q['natoms'])
            out.append(abs(1000 * (e(r, M[('qua', P)]) - e(DD[k], DD[('qua', P)]))))
        return np.array(out)
    models = [('matpes', 'MACE-r$^2$SCAN\n(parent)', '#9467bd'), ('matpes_d3', 'parent\n+ D3(BJ)', '#8c564b'),
              ('mp0', 'MACE-MP-0\n(PBE)', C_MP), ('dp', 'DeepMD\n(PBE-D3BJ)', C_SZ), ('sio2', 'MACE-SiO$_2$\n(r$^2$SCAN+rVV10)', C_OURS)]
    band = json.load(open(_F01_DATA / 'pbe_band.json')) if (_F01_DATA / 'pbe_band.json').exists() else None
    for x, (m, lab, col) in enumerate(models):
        e = _err(m)
        if m == 'dp':
            if band:
                axe.fill_between([x - 0.38, x + 0.38], band['q25'], band['q75'], color='#bbbbbb', alpha=0.6, lw=0, zorder=1)
                axe.plot([x - 0.38, x + 0.38], [band['median']] * 2, color='#777777', lw=0.8, zorder=1)
            else:
                axe.text(x, 0.13, 'PBE-D3(BJ)\nband:\npending', color=RED, fontsize=4.8, ha='center', va='bottom')
        if len(e) == 0:
            axe.text(x, 1.0, 'pending', color=RED, fontsize=5.5, ha='center', va='center', rotation=90); continue
        q1, med, q3 = np.percentile(e, [25, 50, 75])
        axe.plot([x, x], [q1, q3], color=col, lw=3.2, solid_capstyle='butt', zorder=3, alpha=0.85)
        axe.scatter([x], [med], s=26, color='white', edgecolor=col, lw=1.2, zorder=4)
        axe.scatter([x], [e.mean()], s=14, marker='_', color=INK, lw=1.0, zorder=5)
        n = len(e)
        axe.text(x, q3 * 1.35, f'N={n}' + ('' if n >= NTOT else f'/{NTOT}'), fontsize=4.8, ha='center', va='bottom',
                 color=INK if n >= NTOT else RED)
    axe.set_yscale('log'); axe.set_ylim(0.1, 150); axe.set_xlim(-0.6, len(models) - 0.4)
    axe.set_xticks(range(len(models))); axe.set_xticklabels([l for _, l, _ in models], fontsize=5.2)
    axe.set_ylabel(r'$|\Delta E_\mathrm{model}-\Delta E_\mathrm{DFT}|$ vs quartz (meV/atom)', fontsize=6)
    axe.set_title('distance to r$^2$SCAN+rVV10 (energies vs quartz, 5 pressures)', fontsize=6.0, color=MUTED, pad=2)
    h2 = [Line2D([], [], ls='', marker='o', ms=4.5, mfc='white', mec='#555555', label='median'),
          Line2D([], [], color='#555555', lw=3, label='interquartile range'),
          Line2D([], [], ls='', marker='_', ms=6, color=INK, label='mean')]
    axe.legend(handles=h2, loc='upper right', frameon=False, fontsize=5.0, handletextpad=0.4, borderaxespad=0.1)
    axe.spines[['top', 'right']].set_visible(True)
    axe.text(-0.17, 1.02, 'f', transform=axe.transAxes, fontweight='bold', fontsize=9)

out = str(FIGURES_DIR / ('F01_dataset_rationale' if NOF else 'F01_dataset_rationale_with_f'))
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
print('saved')
