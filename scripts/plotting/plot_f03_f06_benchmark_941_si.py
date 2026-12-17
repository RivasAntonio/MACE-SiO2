#!/usr/bin/env python3
"""Figures, tables and numbers of main_2026-12-04.tex that still used the old 728-state set with aligned errors, redone on
the 941 states of Table 1 (energies referenced to each method's own alpha-quartz at the same pressure, no alignment).
Same data and definitions as make_fig_scorecard.py (Figure 2).

Outputs (in --out):
  figures/F_ring_size_941.pdf            main-text figure: |Delta E error| vs largest ring, all pressures
  figures/S_ring_size_by_pressure_941.pdf  the same, one panel per pressure
  figures/F_unseen_large_pore_941.pdf    transfer: parity of Delta E, Delta H and FD for large-pore topologies unseen in training
  figures/S_energy_vs_fd_0GPa_941.pdf    Delta E vs FD at 0 GPa (quartz and SOD references), each model against DFT
  figures/S_energy_vs_fd_pressures_941.pdf  Delta H vs FD at the four non-zero pressures
  si941_tables.tex                       LaTeX tables (S8, S9, S14, S17 pressure summary)
  si941_numbers.json                     numbers quoted in the text
Ring sizes: largest ring of the IZA "ring sizes" field (iza_fw.json); BEA 12, CTH 14, MRE 10 and ZEO-5 16 added by hand;
PCS (no IZA entry here) and the dense polymorphs are left out of the ring analysis.
Unseen: topologies with no frame in the training set of MACE-SiO2 (manifest_parsed.json, intrain and ntrain > 0);
"neither": also absent from the training split of Si-ZEO22 (sizeo22_split.json).
Usage: python make_benchmark_941_si.py --dir DIR_WITH_COMPENDIUM_CSV [--out dataset_analysis]
"""
import argparse, csv, collections, json, os, re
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
ap.add_argument('--meta', default=str(_F02_DATA))
ap.add_argument('--fig-out', default=str(FIGURES_DIR))
a = ap.parse_args()
KJ, GPA_A3 = 96.48533, 1 / 160.21766
MODELS = [('sio2', r'MACE-SiO$_2$', 'MACE-SiO2', '#ff7f0e', 'o'), ('dp', 'DeePMD', 'DeePMD', '#1f77b4', 'D'),
          ('mp0', 'MACE-MP-0', 'MACE-MP-0', '#2ca02c', 'v'), ('matpes', r'MACE-MatPES-r$^2$SCAN', 'parent', '#9467bd', 's')]
PS = [-0.4, -0.2, 0.0, 1.0, 1.5]
DENSE = {'qua', 'quartz', 'cri', 'tri', 'coe'}

D = collections.defaultdict(dict)                      # D[m][(code,P)] = (E per SiO2, V per SiO2) in eV, A^3
for f in ['dft'] + [m[0] for m in MODELS]:
    for r in csv.DictReader(open(f'{a.dir}/compendium_{f}.csv')):
        code = 'quartz' if r['code'].lower() in ('qua', 'quartz') else r['code']
        n = int(r['nSi']); D[r['method']][(code, round(float(r['P_GPa']), 3))] = (float(r['E_eV']) / n, float(r['V_A3']) / n)
D['dft'] = D.pop('DFT')
states = sorted(k for k in D['dft'] if k[0] != 'quartz')


def delta(m, code, P):                                  # Delta E, Delta H (kJ/mol SiO2), FD (T/1000 A^3)
    E, V = D[m][(code, P)]; Eq, Vq = D[m][('quartz', P)]
    dE = (E - Eq) * KJ
    return dE, dE + P * (V - Vq) * GPA_A3 * KJ, 1000 / V


fw = json.load(open(f'{a.meta}/iza_fw.json'))
RING_HAND = {'BEA': 12, 'CTH': 14, 'MRE': 10, 'ZEO-5': 16}


def ring(code):
    if code in RING_HAND:
        return RING_HAND[code]
    r = fw.get(code)
    if isinstance(r, dict) and r.get('rings'):
        return max(int(s.split()[0]) for s in r['rings'].split('·') if s.strip())
    return None


man = json.load(open(f'{a.meta}/manifest_parsed.json'))
train = {e['code'] for e in man if e.get('intrain') and e.get('ntrain', 0) > 0}
sz_train = set(json.load(open(f'{a.meta}/sizeo22_split.json'))['train'])

# per-state table
rows = []
for code, P in states:
    d = delta('dft', code, P)
    for m, *_ in MODELS:
        if (code, P) not in D[m]:
            continue
        x = delta(m, code, P)
        rows.append(dict(model=m, code=code, P=P, ring=ring(code), dense=code in DENSE, seen=code in train,
                         sz=code in sz_train, dE_dft=d[0], dH_dft=d[1], FD_dft=d[2], dE=x[0], dH=x[1], FD=x[2],
                         eE=(x[0] - d[0]) / KJ * 1000 / 3, eH=(x[1] - d[1]) / KJ * 1000 / 3,     # meV/atom
                         eV=100 * (D[m][(code, P)][1] / D['dft'][(code, P)][1] - 1)))
R = collections.defaultdict(list)
for r in rows:
    R[r['model']].append(r)
NUM = {}


def stat(sel, key):
    x = np.array([r[key] for r in sel])
    if len(x) == 0:
        return dict(N=0, MAE=np.nan, RMSE=np.nan, med=np.nan, p90=np.nan)
    return dict(N=len(x), MAE=float(np.abs(x).mean()), RMSE=float(np.sqrt((x ** 2).mean())),
                                                   med=float(np.median(np.abs(x))), p90=float(np.percentile(np.abs(x), 90)))


plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'axes.spines.top': True, 'axes.spines.right': True})
os.makedirs(a.fig_out, exist_ok=True)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.fig_out}/{name}.{ext}', dpi=300)
    plt.close(fig)


def logfmt(axx, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axx.yaxis.set_major_locator(FixedLocator(ticks)); axx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    axx.yaxis.set_minor_formatter(NullFormatter())


# ---------------- ring size ----------------
def ringbox(axx, sel_fn, title=None, legend=False, ms=4.5, lw_iqr=3.2):
    """Per ring bin and model: marker at the median (model colour and shape), thick bar over the interquartile range,
    thin bar from the 5th to the 95th percentile. Narrow distributions stay visible because the marker carries the colour."""
    rings = sorted({r['ring'] for r in rows if r['ring'] and not r['dense']})
    w = 0.8 / len(MODELS)
    for j, (m, lab, _, col, mk) in enumerate(MODELS):
        for i, g in enumerate(rings):
            d = [abs(r['eE']) for r in R[m] if r['ring'] == g and not r['dense'] and sel_fn(r)]
            if not d:
                continue
            x = i + (j - 1.5) * w
            q5, q25, q50, q75, q95 = np.percentile(d, [5, 25, 50, 75, 95])
            axx.plot([x, x], [q5, q95], color=col, lw=0.8, solid_capstyle='butt', zorder=2)
            axx.plot([x, x], [q25, q75], color=col, lw=lw_iqr, solid_capstyle='butt', zorder=3)
            axx.plot([x], [q50], marker=mk, ms=ms, mfc=col, mec='white', mew=0.6, ls='none', zorder=4)
        if legend:
            axx.plot([], [], marker=mk, ms=ms + 1, mfc=col, mec='white', ls='-', lw=lw_iqr, color=col, label=lab)
    n = [len({r['code'] for r in R['sio2'] if r['ring'] == g and not r['dense'] and sel_fn(r)}) for g in rings]
    axx.set_xticks(range(len(rings))); axx.set_xticklabels([f'{g}MR\n({k})' for g, k in zip(rings, n)], fontsize=6.5)
    axx.set_yscale('log'); axx.set_ylim(0.02, 200); logfmt(axx, [0.1, 1, 10, 100])
    axx.set_ylabel(r'|$\Delta E$ error| (meV/atom)'); axx.grid(axis='y', color='0.9', lw=0.5)
    if title:
        axx.set_title(title, fontsize=8)
    return rings


fig, axx = plt.subplots(figsize=(7.0, 3.2), constrained_layout=True)
rings = ringbox(axx, lambda r: True, legend=True)
axx.set_xlabel('largest ring (number of topologies)')
axx.legend(frameon=False, ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.13))
save(fig, 'F_ring_size_941')
NUM['ring'] = {m: {g: stat([r for r in R[m] if r['ring'] == g and not r['dense']], 'eE') for g in rings} for m, *_ in MODELS}
fig, ax = plt.subplots(3, 2, figsize=(7.2, 7.6), constrained_layout=True)
for axx, P in zip(ax.flat, PS):
    ringbox(axx, lambda r, P=P: abs(r['P'] - P) < 1e-6, title=f'{P:+.2f} GPa' if P else '0 GPa', legend=(P == PS[0]))
    axx.tick_params(axis='x', labelsize=5.5)
h, l = ax.flat[0].get_legend_handles_labels()
ax.flat[-1].axis('off'); ax.flat[-1].legend(h, l, frameon=False, fontsize=8, loc='center', markerscale=1.5)
for axx in ax[-1]:
    axx.set_xlabel('largest ring (number of topologies)')
ax[1, 1].set_xlabel('largest ring (number of topologies)')
save(fig, 'S_ring_size_by_pressure_941')

# ---------------- unseen large-pore ----------------
def unseen_lp(r):
    return (not r['seen']) and (not r['dense']) and r['ring'] is not None and r['ring'] >= 12


fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
for axx, (kd, km, lab) in zip(ax, [('dE_dft', 'dE', r'$\Delta E$ (kJ/mol SiO$_2$)'), ('dH_dft', 'dH', r'$\Delta H$ (kJ/mol SiO$_2$)'),
                                    ('FD_dft', 'FD', r'FD (T/1000 $\AA^3$)')]):
    lo, hi = np.inf, -np.inf
    for j, (m, lb, _, col, mk) in enumerate(MODELS):
        s = [r for r in R[m] if unseen_lp(r)]
        x = np.array([r[kd] for r in s]); y = np.array([r[km] for r in s])
        axx.scatter(x, y, s=16, marker=mk, color=col, edgecolor='white', linewidths=0.4, label=lb, zorder=10 - j)
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    pad = 0.04 * (hi - lo); axx.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='0.3', lw=0.6, ls='--', zorder=1)
    axx.set_xlim(lo - pad, hi + pad); axx.set_ylim(lo - pad, hi + pad); axx.set_aspect('equal')
    axx.set_xlabel('DFT ' + lab); axx.set_ylabel('model ' + lab)
for axx, l in zip(ax, 'abc'):
    axx.text(-0.22, 1.03, l, transform=axx.transAxes, fontsize=10, fontweight='bold')
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside upper center', ncol=4, frameon=False, fontsize=7, markerscale=1.3)
save(fig, 'F_unseen_large_pore_941')
U = {}
for m, *_ in MODELS:
    s = [r for r in R[m] if unseen_lp(r)]
    U[m] = dict(N=len(s), topologies=len({r['code'] for r in s}), dE=stat(s, 'eE'), dH=stat(s, 'eH'), V=stat(s, 'eV'),
                FD=dict(MAE=float(np.mean([abs(r['FD'] - r['FD_dft']) for r in s])),
                        RMSE=float(np.sqrt(np.mean([(r['FD'] - r['FD_dft']) ** 2 for r in s])))))
    for name, fn in [('seen', lambda r: r['seen'] and not r['dense']), ('unseen', lambda r: not r['seen'] and not r['dense']),
                     ('neither', lambda r: not r['seen'] and not r['sz'] and not r['dense']), ('dense', lambda r: r['dense'])]:
        s2 = [r for r in R[m] if fn(r)]
        U[m][name] = dict(N=len(s2), topologies=len({r['code'] for r in s2}), dE=stat(s2, 'eE'), dH=stat(s2, 'eH'), V=stat(s2, 'eV'))
NUM['unseen'] = U
NUM['unseen_large_pore_codes'] = sorted({r['code'] for r in R['sio2'] if unseen_lp(r)})
NUM['no_ring'] = sorted({r['code'] for r in rows if r['ring'] is None and not r['dense']})

# ---------------- energy vs FD ----------------
sod0 = {m: delta(m, 'SOD', 0.0)[0] for m in ['dft'] + [x[0] for x in MODELS]} if ('SOD', 0.0) in D['dft'] else None
fig, ax = plt.subplots(2, 4, figsize=(7.2, 4.4), constrained_layout=True, sharex=True)
for row, (ref, ylabel) in enumerate([('qz', r'$\Delta E_\mathrm{quartz}$ (kJ/mol SiO$_2$)'), ('sod', r'$\Delta E_\mathrm{SOD}$ (kJ/mol SiO$_2$)')]):
    for axx, (m, lb, _, col, mk) in zip(ax[row], MODELS):
        s = [r for r in R[m] if abs(r['P']) < 1e-6]
        off_m = sod0[m] if ref == 'sod' else 0.0; off_d = sod0['dft'] if ref == 'sod' else 0.0
        axx.scatter([r['FD_dft'] for r in s], [r['dE_dft'] - off_d for r in s], s=6, color='black', label='DFT', zorder=2)
        axx.scatter([r['FD'] for r in s], [r['dE'] - off_m for r in s], s=8, marker=mk, color=col, alpha=0.8,
                    edgecolor='none', label=lb, zorder=3)
        axx.axhline(0, color='0.4', lw=0.5)
        if row == 0:
            axx.set_title(lb, fontsize=8)
        if row == 1:
            axx.set_xlabel(r'FD (T/1000 $\AA^3$)')
    ax[row, 0].set_ylabel(ylabel)
save(fig, 'S_energy_vs_fd_0GPa_941')
fig, ax = plt.subplots(4, 4, figsize=(7.2, 8.0), constrained_layout=True, sharex=True, sharey='row')
for i, P in enumerate([p for p in PS if p != 0.0]):
    for axx, (m, lb, _, col, mk) in zip(ax[i], MODELS):
        s = [r for r in R[m] if abs(r['P'] - P) < 1e-6]
        axx.scatter([r['FD_dft'] for r in s], [r['dH_dft'] for r in s], s=5, color='black', zorder=2)
        axx.scatter([r['FD'] for r in s], [r['dH'] for r in s], s=7, marker=mk, color=col, alpha=0.8, edgecolor='none', zorder=3)
        axx.axhline(0, color='0.4', lw=0.5)
        if i == 0:
            axx.set_title(lb, fontsize=8)
    ax[i, 0].set_ylabel(f'{P:+.2f} GPa\n' + r'$\Delta H_\mathrm{quartz}$ (kJ/mol SiO$_2$)')
for axx in ax[-1]:
    axx.set_xlabel(r'FD (T/1000 $\AA^3$)')
save(fig, 'S_energy_vs_fd_pressures_941')

# ---------------- below quartz at 0 GPa ----------------
below = {}
for m in ['dft'] + [x[0] for x in MODELS]:
    zz = [c for (c, P) in D[m] if abs(P) < 1e-6 and c != 'quartz' and c not in DENSE and (c, 0.0) in D['dft']]
    below[m] = (sum(delta(m, c, 0.0)[0] < 0 for c in zz), len(zz))
NUM['below_quartz_0GPa_zeolites'] = below
mp = sorted([r for r in R['mp0'] if abs(r['P']) < 1e-6 and not r['dense']], key=lambda r: r['dE'])[:12]

# ---------------- LaTeX tables ----------------
T = []
T.append('% ---- Table S8: frameworks placed below alpha-quartz by MACE-MP-0 at 0 GPa (941-state benchmark) ----')
T.append(r'\begin{tabular}{lcccccc}\toprule')
T.append(r'\textbf{Topology} & \textbf{FD (\MPzero{})} & \multicolumn{5}{c}{$\Delta E_{\mathrm{quartz}}$ (kJ/mol SiO$_2$)} \\ \cmidrule(lr){3-7}')
T.append(r' & (T/1000~\AA$^3$) & \MPzero{} & \MACEft{} & \texttt{DeepMD} & parent & DFT \\ \midrule')
for r in mp:
    v = {m: delta(m, r['code'], 0.0)[0] for m in ['mp0', 'sio2', 'dp', 'matpes', 'dft']}
    T.append(rf"\textbf{{{r['code']}}} & {r['FD']:.2f} & {v['mp0']:+.2f} & {v['sio2']:+.2f} & {v['dp']:+.2f} & {v['matpes']:+.2f} & {v['dft']:+.2f} \\")
T.append(r'\midrule')
T.append(r'\textbf{Below quartz} & --- & ' + ' & '.join(rf"\textbf{{{below[m][0]} / {below[m][1]}}}" for m in ['mp0', 'sio2', 'dp', 'matpes', 'dft']) + r' \\')
T.append(r'\bottomrule\end{tabular}')
T.append('')
T.append('% ---- Table S9: large-pore topologies (>=12MR) without frames in the training set ----')
T.append(r'\begin{tabular}{lcccc}\toprule')
T.append(r'\textbf{Quantity} & \MACEft{} & \texttt{DeepMD} & \MPzero{} & parent \\ & \multicolumn{4}{c}{(MAE / RMSE)} \\ \midrule')
for key, lab, fmt in [('dE', r'$\Delta E_{\mathrm{quartz}}$ (meV/atom)', '{:.2f}'), ('dH', r'$\Delta H_{\mathrm{quartz}}$ (meV/atom)', '{:.2f}'),
                      ('V', r'Cell volume (\%)', '{:.2f}'), ('FD', r'Framework density (T/1000~\AA$^3$)', '{:.2f}')]:
    T.append(lab + ' & ' + ' & '.join((fmt + ' / ' + fmt).format(U[m][key]['MAE'], U[m][key]['RMSE']) for m, *_ in MODELS) + r' \\')
T.append(r'\bottomrule\end{tabular}')
T.append('')
T.append('% ---- Table S14 (multi-pressure) and S17 (pressure summary) ----')
T.append(r'\begin{tabular}{lcccccc}\toprule')
T.append(r'\textbf{Pressure} & \textbf{States} & \textbf{Model} & \textbf{MAE $\Delta E$} & \textbf{Median $|\Delta E|$} & \textbf{MAE $\Delta H$} & \textbf{Vol.\ MAE} \\')
T.append(r'(GPa) & ($N$) & & (meV/atom) & (meV/atom) & (meV/atom) & (\%) \\ \midrule')
for P in PS:
    for j, (m, _, tex, *_r) in enumerate(MODELS):
        s = [r for r in R[m] if abs(r['P'] - P) < 1e-6]
        e, h, v = stat(s, 'eE'), stat(s, 'eH'), stat(s, 'eV')
        name = {'sio2': r'\MACEft{}', 'dp': r'\texttt{DeepMD}', 'mp0': r'\MPzero{}', 'matpes': 'parent'}[m]
        T.append((f'${P:+.2f}$ & {len(s)}' if j == 0 else ' & ') + f' & {name} & {e["MAE"]:.2f} & {e["med"]:.2f} & {h["MAE"]:.2f} & {v["MAE"]:.2f} \\\\')
    T.append(r'\midrule' if P != PS[-1] else r'\bottomrule\end{tabular}')
T.append('')
T.append(r'\begin{tabular}{lccccccc}\toprule')
T.append(r'\textbf{Pressure} & \textbf{States} & \textbf{Median $|\Delta E|$} & \textbf{90th \% $|\Delta E|$} & \textbf{MAE} & \textbf{RMSE} & \textbf{Vol.\ MAE} & $R^2$ \\')
T.append(r'(GPa) & ($N$) & (meV/atom) & (meV/atom) & (meV/atom) & (meV/atom) & (\%) & \\ \midrule')
for P in PS + ['all']:
    s = [r for r in R['sio2'] if P == 'all' or abs(r['P'] - P) < 1e-6]
    e, v = stat(s, 'eE'), stat(s, 'eV')
    x = np.array([r['dE_dft'] for r in s]); y = np.array([r['dE'] for r in s]); r2 = 1 - ((y - x) ** 2).sum() / ((x - x.mean()) ** 2).sum()
    lab = r'\textbf{Overall}' if P == 'all' else f'${P:+.2f}$'
    T.append(f'{lab} & {len(s)} & {e["med"]:.2f} & {e["p90"]:.2f} & {e["MAE"]:.2f} & {e["RMSE"]:.2f} & {v["MAE"]:.2f} & {r2:.4f} \\\\')
T.append(r'\bottomrule\end{tabular}')
open(f'{a.out}/si941_tables.tex', 'w').write('\n'.join(T) + '\n')
NUM['states_per_pressure'] = {str(P): len([r for r in R['sio2'] if abs(r['P'] - P) < 1e-6]) for P in PS}
NUM['topologies_per_pressure'] = {str(P): len({r['code'] for r in R['sio2'] if abs(r['P'] - P) < 1e-6}) for P in PS}
if sod0:
    s = [r for r in R['sio2'] if abs(r['P']) < 1e-6]
    NUM['sod_ref_MAE_kJ'] = {m: float(np.mean([abs((delta(m, r['code'], 0.0)[0] - sod0[m]) - (r['dE_dft'] - sod0['dft'])) for r in s]))
                             for m, *_ in MODELS}
json.dump(NUM, open(f'{a.out}/si941_numbers.json', 'w'), indent=1, default=float)
print(json.dumps({k: NUM[k] for k in ['below_quartz_0GPa_zeolites', 'no_ring', 'states_per_pressure', 'topologies_per_pressure']}, default=float))
print('unseen large-pore:', U['sio2']['topologies'], 'topologies', U['sio2']['N'], 'states')
for m, *_ in MODELS:
    u = U[m]
    print(f"{m:7s} LP-unseen dE {u['dE']['MAE']:.2f}/{u['dE']['RMSE']:.2f} dH {u['dH']['MAE']:.2f} V {u['V']['MAE']:.2f} FD {u['FD']['MAE']:.2f} | "
          f"seen {u['seen']['topologies']}t {u['seen']['dE']['MAE']:.2f} unseen {u['unseen']['topologies']}t {u['unseen']['dE']['MAE']:.2f} "
          f"neither {u['neither']['topologies']}t {u['neither']['dE']['MAE']:.2f}/{u['neither']['dH']['MAE']:.2f} dense {u['dense']['dE']['MAE']:.2f}")
print('SOD-ref MAE kJ:', NUM.get('sod_ref_MAE_kJ'))
for m, *_ in MODELS:
    print(m, 'ring medians:', {g: round(v['med'], 2) for g, v in NUM['ring'][m].items()})
