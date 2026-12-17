#!/usr/bin/env python3
"""Figure 5 of the article: RHO (left) and PWN (right) under pressure, three rows:
  a,b  relative volume V/V0
  c,d  mean elliptic distortion Delta of the 8-rings (rings8.delta)
  e,f  enthalpy of the distorted form minus that of the centric form, H_dist - H_cen (meV/atom); the centric form is
       the branch with Im-3m imposed (rho_pwn_branches.py --paths sym) when available, so that dH extends beyond
       the mechanical limit, as the symmetric DFT relaxations do

Potentials: the two sequential branches of rho_pwn_branches.py (--opt bfgs by default: BFGS+RFO; solid line =
compression from the centric DFT structure, dashed = decompression from the collapsed DFT structure). In e,f, dH at each
pressure where the compression branch is still centric and the decompression branch still distorted.
DFT (dft_rho_pwn.json, written from the r2SCAN+rVV10 calculations, 700 eV):
  RHO  compression scan (centric to 1.1 GPa, collapsed from 1.2 GPa nominal; volumes only) and single points of
       the centric form (-0.4 to 0 GPa), of the distorted branch (0.2-1.1 GPa) and of the collapsed form (1.0, 1.5);
  PWN  relaxations of the centric form (0-1.25 GPa) and of the distorted form (0.7-1.9 GPa), last ionic step.
In a-d the DFT points are drawn at their converged pressure, P + 0.013 GPa per T/1000 A^3 (Pulay stress of the
reference, Methods); in e,f at the nominal pressure, since E + PV at the nominal pressure is correct to second order.

Usage (rubia, in Pressure_multihead; needs rings8.py and mace_sio2_style.py in dataset_analysis):
  python dataset_analysis/make_fig5_rho_pwn.py                 # BFGS+RFO runs (dataset_analysis/rho_pwn_bfgs)
  python dataset_analysis/make_fig5_rho_pwn.py --dir dataset_analysis/rho_pwn --tag fire
Output: dataset_analysis/F05_rho_pwn.{pdf,png} (or _fire) and the table of crossings on screen.
"""
import argparse, json, os, sys
import numpy as np
import sys
from pathlib import Path
_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, FIGURES_DIR
_F05_PROC = _SCRIPTS_ROOT / 'processing' / 'fig5_rho_pwn'
sys.path.insert(0, str(_F05_PROC))
_F05_DATA = DATA_DIR / 'F05_rho_pwn'
from ase.io import read
import rings8
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mace_sio2_style as st

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default=str(_F05_DATA / 'rho_pwn_bfgs'))
ap.add_argument('--models', default='sio2,dp,mp0')
ap.add_argument('--dft', default=str(_F05_DATA / 'dft_rho_pwn.json'))
ap.add_argument('--starts', default=str(_F05_DATA / 'rho_pwn_starts.extxyz'))
ap.add_argument('--tag', default='')
ap.add_argument('--out', default=str(FIGURES_DIR))
ap.add_argument('--eps', action='store_true')
a = ap.parse_args()
FWS = ['RHO', 'PWN']
EV_A3 = 160.21766
CEN = 0.5                      # A: Delta below this = centric form

starts = {(s.info['fw'], s.info['path']): s for s in read(a.starts, index=':')}
rings = {k: rings8.rings_of(s) for k, s in starts.items()}


def branches(m, fw):
    """{path: sorted list of (P, V, H, Delta)} for one model and framework; Delta from the saved structures."""
    jf = f'{a.dir}/{m}.jsonl'
    if not os.path.exists(jf):
        return None
    rec = [json.loads(l) for l in open(jf)]
    out = {}
    for path in ('up', 'down', 'sym'):
        rows = [r for r in rec if r['fw'] == fw and r['path'] == path]
        xf = f'{a.dir}/{m}_{fw}_{path}.extxyz'
        if not rows or not os.path.exists(xf):
            continue
        frames = read(xf, index=':')
        dl = {round(f.info['P'], 3): rings8.delta(f, rings[(fw, 'down' if path == 'down' else 'up')]) for f in frames}
        out[path] = sorted((r['P'], r['V'], r['H'], dl.get(round(r['P'], 3), np.nan)) for r in rows)
    return out


def crossing(pts):
    for (p1, h1), (p2, h2) in zip(pts, pts[1:]):
        if h1 == 0:
            return p1
        if np.sign(h1) != np.sign(h2):
            return p1 - h1 * (p2 - p1) / (h2 - h1)
    if pts and abs(pts[0][1]) < 0.2:
        return pts[0][0]       # no sign change: the distorted branch merges continuously into the centric one
    return None


def dH_potential(B):
    """Distorted form: decompression branch where still distorted. Centric form: the branch with Im-3m imposed (sym)
    when it exists, which extends beyond the mechanical limit as the symmetric DFT relaxations; otherwise the
    compression branch while still centric."""
    dn = {round(p, 3): (h, d) for p, v, h, d in B.get('down', [])}
    cen = B.get('sym') or B.get('up', [])
    cen = {round(p, 3): (h, d) for p, v, h, d in cen}
    return [(p, 1000 * (dn[p][0] - cen[p][0])) for p in sorted(set(cen) & set(dn)) if cen[p][1] < CEN <= dn[p][1]]


# ---------------------------------------------------------------- DFT
D = json.load(open(a.dft))
def conv_P(r):
    return st.dft_converged_pressure(r['P'], st.framework_density(r['nSi'], r['V']))


def dft_dH(fw):
    cen = {round(r['P'], 3): r['H'] for r in D if r['fw'] == fw and r['form'] == 'centric'}
    dis = {}
    for r in D:
        if r['fw'] == fw and r['form'] == 'distorted' and r['set'] != 'scan':
            dis[round(r['P'], 3)] = r['H']
    return [(p, 1000 * (dis[p] - cen[p])) for p in sorted(set(cen) & set(dis))]


def dft_V0(fw):
    c = sorted((conv_P(r), r['V']) for r in D if r['fw'] == fw and r['form'] == 'centric')
    P, V = zip(*c)
    return float(np.interp(0.0, P, V))


# ---------------------------------------------------------------- figure
st.use()
fig, ax = plt.subplots(3, 2, figsize=(st.W2, 7.4), sharex='col')
table = []
for j, fw in enumerate(FWS):
    # DFT
    V0 = dft_V0(fw)
    pts = sorted((conv_P(r), r['V'] / V0, r['delta']) for r in D if r['fw'] == fw)
    ax[0, j].plot([p for p, v, d in pts], [v for p, v, d in pts], **st.style('dft', markersize=4, linestyle='none'))
    pd_ = [(p, d) for p, v, d in pts if d is not None]
    pd_ += [(conv_P(r), 0.0) for r in D if r['fw'] == fw and r['set'] == 'scan' and r['form'] == 'centric']
    ax[1, j].plot(*zip(*sorted(pd_)), **st.style('dft', markersize=4, linestyle='none'))
    dd = dft_dH(fw)
    if dd:
        ax[2, j].plot(*zip(*dd), **st.style('dft', markersize=4.5, linestyle='none'))
    cx = crossing(dd)
    table.append((fw, 'DFT', cx, dd[-1] if dd else None))
    # potentials
    for m in a.models.split(','):
        B = branches(m, fw)
        if not B:
            continue
        for path, ls, lw in (('up', '-', 1.1), ('down', '--', 0.9)):      # sym branch only enters e,f
            if path not in B:
                continue
            P, V, H, dl = zip(*B[path])
            V0m = V[int(np.argmin(np.abs(P)))] if path == 'up' else None
            if path == 'up':
                V0_model = V0m
            # markers every ~0.1 GPa; filled on compression, open on decompression
            me = max(1, int(round(0.1 / np.median(np.abs(np.diff(P)))))) if len(P) > 1 else 1
            kw = st.style(m, markersize=3.2, markevery=me, lw=lw, linestyle=ls)
            if path == 'down':
                kw.update(markerfacecolor='white', markeredgecolor=st.MODELS[m]['color'], markeredgewidth=0.8)
            ax[0, j].plot(P, np.array(V) / V0_model, **kw)
            ax[1, j].plot(P, dl, **kw)
        h = dH_potential(B)
        if h:
            st.series(ax[2, j], *zip(*h), m, markersize=3.5, lw=0.9)
        table.append((fw, m, crossing(h), h[-1] if h else None))
    ax[2, j].axhline(0, color='0.6', lw=0.6, zorder=0)
    ax[0, j].set_title(fw, fontsize=9, fontweight='bold')
ax[0, 0].set_ylabel(r'$V/V_0$')
ax[1, 0].set_ylabel(r'$\Delta$ (Å)')
ax[2, 0].set_ylabel(r'$H_\mathrm{distorted}-H_\mathrm{centric}$' + '\n(meV/atom)')
for j in range(2):
    ax[2, j].set_xlabel('pressure (GPa)')
for k, axx in enumerate(ax.flat):
    st.panel_label(axx, 'abcdef'[k])
ax[1, 0].text(0.03, 0.97, 'solid, filled: compression\ndashed, open: decompression', transform=ax[1, 0].transAxes,
              ha='left', va='top', fontsize=6.5)
st.legend_top(fig, ax, ['dft'] + a.models.split(','))
name = f'{a.out}/F05_rho_pwn' + (f'_{a.tag}' if a.tag else '')
st.save(fig, name, eps=a.eps)
print(f"{'fw':4s} {'method':6s} {'crossing (GPa)':>14s}  {'last dH (P, meV/atom)':>22s}")
for fw, m, cx, last in table:
    c = f'{cx:.2f}' if cx is not None else '-'
    l = f'{last[1]:+.1f} at {last[0]:.2f}' if last else '-'
    print(f'{fw:4s} {m:6s} {c:>14s}  {l:>22s}')
print('written', name + '.pdf')
