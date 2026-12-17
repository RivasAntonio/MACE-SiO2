"""Volume per T atom sampled by our data and by Si-ZEO22 for the 25 shared topologies, relative to the r2SCAN+rVV10
relaxed volume at 0 GPa (Fig. 1d of the dataset figure). V0: single point of the data set at 0 GPa (700/1400 eV) or,
for AST, ITE, ITW and PHI, which have none, the compendium relaxation at 0 GPa (500/1500 eV, volumes about 0.3% larger).
Our configurations: ours_recs.pkl (validation and test files, a random 20% of the data set). Si-ZEO22: all the
configurations of each topology (Si-ZEO22/data/<code>.npz). Output: panel_d_v0.json."""
import pickle, json, numpy as np, pandas as pd
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
recs = pickle.load(open('ours_recs.pkl', 'rb')); sp = pickle.load(open('sp_frames.pkl', 'rb'))
g = pickle.load(open('geom_compare.pkl', 'rb')); shared = sorted(set(g['ours']) & set(g['sizeo22']))
d = pd.read_csv('compendium_dft.csv'); d = d[d.P_GPa == 0.0].set_index('code')
SZ = ROOT+'/Si-ZEO22/data'
rows = []
for c in shared:
    v = [r['V'] / r['nSi'] for r in sp if r['code'] == c and r['P'] == 0.0]
    V0, src = (v[0], 'dataset 700 eV') if v else (d.loc[c].V_A3 / d.loc[c].nSi, 'compendium 500 eV')
    vo = np.array([r['atoms'].get_volume() / (r['atoms'].numbers == 14).sum() for r in recs if r['code'] == c])
    z = np.load(f'{SZ}/{c.lower()}.npz'); sym = np.asarray(z['symbols'])
    nsi = int((sym == 'Si').sum()) if sym.dtype.kind in 'US' else int((sym == 14).sum())
    vs = np.abs(np.linalg.det(z['cells'])) / nsi
    rel = lambda x: float(100 * (x / V0 - 1))
    rows.append(dict(code=c, V0=float(V0), V0_src=src, n_ours=len(vo), n_sz=len(vs),
                     ours_p2=rel(np.percentile(vo, 2)), ours_p98=rel(np.percentile(vo, 98)), ours_min=rel(vo.min()),
                     sz_p2=rel(np.percentile(vs, 2)), sz_p98=rel(np.percentile(vs, 98)), sz_median=rel(np.median(vs)),
                     relaxed={str(r['P']): rel(r['V'] / r['nSi']) for r in sp if r['code'] == c}))
json.dump(rows, open('panel_d_v0.json', 'w'), indent=1)
print('mean 2-98%% range: ours %.1f, Si-ZEO22 %.1f' % (np.mean([r['ours_p98'] - r['ours_p2'] for r in rows]),
                                                      np.mean([r['sz_p98'] - r['sz_p2'] for r in rows])))
