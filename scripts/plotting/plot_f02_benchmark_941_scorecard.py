#!/usr/bin/env python3
"""Benchmark figure of main_2026-12-04.tex (replaces T_10_energy_volume_performance_scorecard.png, which used the old
set of 728 states and errors after subtracting each model's mean error). Same states and definitions as Table 1
(tab:main_scorecard): 941 relaxed states of 199 frameworks at five pressures, each potential relaxing every state from
the DFT structure; energies referenced to each method's own alpha-quartz at the same pressure, no alignment.

  err_dE = [E_m(X)-E_m(qz)] - [E_DFT(X)-E_DFT(qz)]   (meV/atom, per SiO2 / 3)
  err_dH = err_dE + P [ (V_m(X)-V_m(qz)) - (V_DFT(X)-V_DFT(qz)) ]
  err_V  = V_m(X)/V_DFT(X) - 1   (%)

Panels: (a) Delta H MAE and RMSE; (b) volume MAE and median signed error; (c) Delta H MAE vs pressure;
(d) volume MAE vs pressure; (e) ECDF of |err_dH|; (f) ECDF of |err_V|.
Input: compendium_{dft,sio2,dp,mp0,matpes}.csv (method,code,P_GPa,natoms,nSi,E_eV,V_A3,...).
Output: figures/F_benchmark_941.{pdf,png} and benchmark_941_errors.csv; prints the numbers of Table 1 as a check.
Usage: python make_fig_scorecard.py [--dir DIR_WITH_CSV] [--out DIR]
"""
import argparse, csv, collections, os
import sys
from pathlib import Path
_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, FIGURES_DIR
_F02_DATA = DATA_DIR / 'F02_benchmark_941'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default=str(_F02_DATA)); ap.add_argument('--out', default=str(_F02_DATA))
ap.add_argument('--fig-out', default=str(FIGURES_DIR))
a = ap.parse_args()
GPA_A3 = 1 / 160.21766
MODELS = [('sio2', 'MACE-SiO$_2$', '#ff7f0e', 'o'), ('dp', 'DeePMD', '#1f77b4', 'D'),
          ('mp0', 'MACE-MP-0', '#2ca02c', 'v'), ('matpes', 'MACE-MatPES-r$^2$SCAN', '#9467bd', 's')]
PS = [-0.4, -0.2, 0.0, 1.0, 1.5]

D = collections.defaultdict(dict)
for f in ['dft'] + [m[0] for m in MODELS]:
    for r in csv.DictReader(open(f'{a.dir}/compendium_{f}.csv')):
        code = 'quartz' if r['code'].lower() in ('qua', 'quartz') else r['code']
        n = int(r['nSi']); D[r['method']][(code, round(float(r['P_GPa']), 3))] = (float(r['E_eV']) / n, float(r['V_A3']) / n)
ERR = {}
for m, *_ in MODELS:
    rows = []
    for (code, P), (Ed, Vd) in D['DFT'].items():
        if code == 'quartz' or (code, P) not in D[m]:
            continue
        E, V = D[m][(code, P)]; Eq, Vq = D[m][('quartz', P)]; Eqd, Vqd = D['DFT'][('quartz', P)]
        eE = (E - Eq) - (Ed - Eqd); eH = eE + P * ((V - Vq) - (Vd - Vqd)) * GPA_A3
        rows.append((code, P, 1000 * eE / 3, 1000 * eH / 3, 100 * (V / Vd - 1)))
    ERR[m] = rows

with open(f'{a.out}/benchmark_941_errors.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['model', 'code', 'P_GPa', 'err_dE_meV_atom', 'err_dH_meV_atom', 'err_V_pct'])
    for m in ERR:
        w.writerows([(m,) + r for r in ERR[m]])
print(f"{'model':8s} {'N':>4s} {'dE MAE':>7s} {'dH MAE':>7s} {'dH RMSE':>7s} {'V MAE%':>7s} {'V med%':>7s} {'<qz@0':>6s}")
for m, *_ in MODELS:
    x = np.array([r[2:] for r in ERR[m]]); P = np.array([r[1] for r in ERR[m]])
    below = sum(1 for (c, p), (E, V) in D[m].items() if p == 0 and c != 'quartz' and E < D[m][('quartz', 0.0)][0])
    print(f"{m:8s} {len(x):4d} {np.abs(x[:, 0]).mean():7.2f} {np.abs(x[:, 1]).mean():7.2f} "
          f"{np.sqrt((x[:, 1] ** 2).mean()):7.2f} {np.abs(x[:, 2]).mean():7.2f} {np.median(x[:, 2]):7.2f} {below:6d}")

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.spines.top': True, 'axes.spines.right': True})
fig, ax = plt.subplots(3, 2, figsize=(7.0, 8.0), constrained_layout=True)
xs = np.arange(len(MODELS)); bw = 0.38


def fmt_log(axx):
    from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
    axx.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100]))
    axx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); axx.yaxis.set_minor_formatter(NullFormatter())


def bars(axx, vals_a, vals_b, lab_a, lab_b, ylab, log):
    for i, (m, lab, col, mk) in enumerate(MODELS):
        for j, (v, hatch) in enumerate([(vals_a[i], None), (vals_b[i], '////')]):
            x0 = i + (j - 0.5) * bw
            axx.bar(x0, v, bw * 0.92, color=col if hatch is None else 'white', edgecolor=col, hatch=hatch, linewidth=0.8)
            axx.text(x0, v * (1.08 if log else 1) + (0 if log else 0.05 * max(np.abs(vals_b))), f'{v:.2f}' if abs(v) < 10 else f'{v:.1f}',
                     ha='center', va='bottom', fontsize=6.5)
    axx.set_xticks(xs); axx.set_xticklabels([m[1] for m in MODELS], rotation=15, fontsize=7)
    axx.set_ylabel(ylab)
    if log:
        axx.set_yscale('log'); axx.set_ylim(0.5, 100); fmt_log(axx)
    from matplotlib.patches import Patch
    axx.legend(handles=[Patch(facecolor='0.5', edgecolor='0.5', label=lab_a),
                        Patch(facecolor='white', edgecolor='0.5', hatch='////', label=lab_b)], frameon=False, fontsize=7)


H = [np.array([r[3] for r in ERR[m[0]]]) for m in MODELS]
Vv = [np.array([r[4] for r in ERR[m[0]]]) for m in MODELS]
Pp = [np.array([r[1] for r in ERR[m[0]]]) for m in MODELS]
bars(ax[0, 0], [np.abs(h).mean() for h in H], [np.sqrt((h ** 2).mean()) for h in H], 'MAE', 'RMSE',
     r'$\Delta H$ error vs. DFT (meV/atom)', True)
bars(ax[0, 1], [np.abs(v).mean() for v in Vv], [np.median(v) for v in Vv], 'MAE', 'median (signed)',
     'volume error vs. DFT (%)', False)
ax[0, 1].axhline(0, color='0.3', lw=0.6)
for k, (col_ax, arr, ylab, log) in enumerate([(ax[1, 0], H, r'$\Delta H$ MAE (meV/atom)', True),
                                              (ax[1, 1], Vv, 'volume MAE (%)', False)]):
    for (m, lab, col, mk), y, P in zip(MODELS, arr, Pp):
        col_ax.plot(PS, [np.abs(y[np.isclose(P, p)]).mean() for p in PS], marker=mk, color=col, lw=2, ms=6,
                    markeredgecolor='white', markeredgewidth=0.8, label=lab)
    col_ax.set_xlabel('pressure (GPa)'); col_ax.set_ylabel(ylab); col_ax.set_xticks(PS)
    if log:
        col_ax.set_yscale('log'); col_ax.set_ylim(0.5, 100); fmt_log(col_ax)
        col_ax.grid(axis='y', color='0.9', lw=0.5)
h, l = ax[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc='outside upper center', ncol=4, frameon=False, fontsize=8)
for col_ax, arr, xlab in [(ax[2, 0], H, r'|$\Delta H$ error| (meV/atom)'), (ax[2, 1], Vv, '|volume error| (%)')]:
    for (m, lab, col, mk), y in zip(MODELS, arr):
        s = np.sort(np.abs(y)); col_ax.step(s, np.arange(1, len(s) + 1) / len(s), where='post', color=col, lw=2, label=lab)
    col_ax.set_xscale('log'); col_ax.set_xlabel(xlab); col_ax.set_ylabel('fraction of states'); col_ax.set_ylim(0, 1.01)
    col_ax.grid(color='0.9', lw=0.5)
ax[2, 1].set_xlim(1e-3, None)
for axx, l in zip(ax.flat, 'abcdef'):
    axx.text(-0.16, 1.04, l, transform=axx.transAxes, fontsize=10, fontweight='bold')
os.makedirs(a.fig_out, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(f'{a.fig_out}/F02_benchmark_941.{ext}', dpi=300)
print('written', f'{a.fig_out}/F02_benchmark_941.pdf')
