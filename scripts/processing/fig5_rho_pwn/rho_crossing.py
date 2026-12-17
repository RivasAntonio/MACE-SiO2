#!/usr/bin/env python3
"""Enthalpy crossing of the centric and collapsed forms of RHO for each potential, from the two sequential branches of
rho_pwn_branches.py (up: compression of the centric form; down: decompression of the collapsed form).

For every pressure at which the up branch is still centric (dT < 0.5 A) and the down branch is still distorted
(dT >= 0.5 A), dH = H(down) - H(up) per atom; the crossing is the zero of dH (linear interpolation). Also printed:
the mechanical limits (last centric pressure of the up branch, first centric pressure of the down branch) and
dH at 0.95-1.0 GPa. The enthalpies use the pressure of each potential; the DFT crossing is not affected by the Pulay
stress of the reference (E + PV at the nominal pressure is correct to second order), so the comparison is direct.

DFT (r2SCAN+rVV10, main text): crossing 0.28 GPa; collapsed form 13.8 meV/atom lower at 1.0 GPa; compression
bracket 1.1-1.2 GPa nominal (1.3-1.4 GPa converged).

Usage (rubia, in Pressure_multihead):
  python dataset_analysis/rho_crossing.py                       # BFGS+RFO (rho_pwn_bfgs) and FIRE+RFO (rho_pwn)
  python dataset_analysis/rho_crossing.py --dirs dataset_analysis/rho_pwn_bfgs
Output: dataset_analysis/rho_crossing.csv and dataset_analysis/F_rho_crossing.{pdf,png}.
"""
import argparse, csv, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--dirs', default='dataset_analysis/rho_pwn_bfgs,dataset_analysis/rho_pwn')
ap.add_argument('--models', default='sio2,dp,mp0,matpes')
ap.add_argument('--fw', default='RHO')
ap.add_argument('--out', default='dataset_analysis')
a = ap.parse_args()
DFT = dict(crossing=0.28, dH1=-13.8)
CENTRIC = 0.5          # A, mean T-T diagonal difference of the 8-rings


def load(d, m):
    f = f'{d}/{m}.jsonl'
    if not os.path.exists(f):
        return None
    R = [json.loads(l) for l in open(f)]
    R = [r for r in R if r['fw'] == a.fw]
    up = {round(r['P'], 3): r for r in R if r['path'] == 'up'}
    dn = {round(r['P'], 3): r for r in R if r['path'] == 'down'}
    return up, dn


def analyse(up, dn):
    both = sorted(set(up) & set(dn))
    pts = [(P, 1000 * (dn[P]['H'] - up[P]['H'])) for P in both if up[P]['dT'] < CENTRIC <= dn[P]['dT']]
    cross = None
    for (p1, h1), (p2, h2) in zip(pts, pts[1:]):
        if h1 == 0:
            cross = p1; break
        if np.sign(h1) != np.sign(h2):
            cross = p1 - h1 * (p2 - p1) / (h2 - h1); break
    if cross is None and pts and abs(pts[0][1]) < 0.2:
        cross = pts[0][0]      # no sign change: the distorted branch merges continuously into the centric one here
    up_c = [P for P in sorted(up) if up[P]['dT'] < CENTRIC]
    up_lim = None
    for P in sorted(up):                                  # first distorted pressure of the up branch
        if up[P]['dT'] >= CENTRIC:
            up_lim = P; break
    dn_lim = None
    for P in sorted(dn, reverse=True):                    # first centric pressure of the down branch
        if dn[P]['dT'] < CENTRIC:
            dn_lim = P; break
    dH1 = None
    for P in (1.0, 0.95, 0.9):
        if P in dict(pts):
            dH1 = (P, dict(pts)[P]); break
    nconv = sum(not r['conv'] for r in list(up.values()) + list(dn.values()))
    return dict(pts=pts, cross=cross, up_lim=up_lim, last_centric=up_c[-1] if up_c else None, dn_lim=dn_lim,
                dH1=dH1, not_converged=nconv, n=(len(up), len(dn)))


rows, curves = [], {}
print(f"{'set':10s} {'model':7s} {'n up/down':>9s} {'crossing':>8s} {'up: distorts at':>15s} {'down: centric at':>16s} "
      f"{'dH near 1 GPa':>14s} {'not conv':>8s}")
print(f"{'DFT':10s} {'':7s} {'':>9s} {DFT['crossing']:8.2f} {'1.2 (nominal)':>15s} {'-':>16s} {DFT['dH1']:+10.1f} @1.0 {'':>8s}")
for d in a.dirs.split(','):
    tag = 'BFGS+RFO' if d.rstrip('/').endswith('_bfgs') else 'FIRE+RFO'
    for m in a.models.split(','):
        L = load(d, m)
        if not L:
            continue
        r = analyse(*L)
        curves[(tag, m)] = (L, r)
        dh = f"{r['dH1'][1]:+.1f} @{r['dH1'][0]:.2f}" if r['dH1'] else '-'
        cr = f"{r['cross']:.2f}" if r['cross'] is not None else '-'
        print(f"{tag:10s} {m:7s} {r['n'][0]:4d}/{r['n'][1]:<4d} {cr:>8s} {str(r['up_lim']):>15s} {str(r['dn_lim']):>16s} "
              f"{dh:>14s} {r['not_converged']:8d}")
        rows.append(dict(set=tag, model=m, n_up=r['n'][0], n_down=r['n'][1], crossing_GPa=r['cross'],
                         up_first_distorted_GPa=r['up_lim'], down_first_centric_GPa=r['dn_lim'],
                         dH_near_1GPa_meV=r['dH1'][1] if r['dH1'] else None,
                         dH_at_GPa=r['dH1'][0] if r['dH1'] else None, not_converged=r['not_converged']))
if not rows:
    sys.exit('no data yet')
with open(f'{a.out}/rho_crossing.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- figure: V/V0 of both branches and dH(P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mace_sio2_style as st
st.use()
tags = sorted({t for t, _ in curves}, reverse=True)           # BFGS+RFO first
fig, ax = plt.subplots(len(tags), 2, figsize=(st.W2, 2.5 * len(tags)), squeeze=False)
for i, tag in enumerate(tags):
    for m in a.models.split(','):
        if (tag, m) not in curves:
            continue
        (up, dn), r = curves[(tag, m)]
        V0 = up[min(up, key=abs)]['V']
        for br, ls in ((up, '-'), (dn, '--')):
            P = sorted(br)
            ax[i, 0].plot(P, [br[p]['V'] / V0 for p in P], ls, **st.style(m, markersize=3, label=None))
        if r['pts']:
            P, h = zip(*r['pts'])
            st.series(ax[i, 1], P, h, m, markersize=3)
    ax[i, 1].axhline(0, color='0.6', lw=0.6)
    ax[i, 1].plot([DFT['crossing']], [0], marker='o', color='k', mfc='white', ms=6, ls='none', zorder=6)
    ax[i, 1].plot([1.0], [DFT['dH1']], marker='o', color='k', mfc='white', ms=6, ls='none', zorder=6,
                  label=st.MODELS['dft']['label'])
    ax[i, 0].set_ylabel(r'$V/V_0$')
    ax[i, 1].set_ylabel(r'$H_\mathrm{collapsed}-H_\mathrm{centric}$ (meV/atom)')
    ax[i, 0].text(0.97, 0.95, f'{tag}\nsolid: compression\ndashed: decompression', transform=ax[i, 0].transAxes,
                  ha='right', va='top', fontsize=6.5)
    for j in range(2):
        st.panel_label(ax[i, j], 'abcdef'[2 * i + j])
for j in range(2):
    ax[-1, j].set_xlabel('pressure (GPa)')
st.legend_top(fig, ax, ['dft'] + [m for m in a.models.split(',') if any(k[1] == m for k in curves)])
st.save(fig, f'{a.out}/F_rho_crossing')
print('written', f'{a.out}/rho_crossing.csv', f'{a.out}/F_rho_crossing.pdf')
