"""Writes env_pca_slim.pkl: env_pca.pkl without the SOAP vectors (417 MB -> a few MB); make_fig1.py only needs
the projections (Y), the pressures (P), the coverage threshold (thr) and the nearest-neighbour distances (d_all)."""
import pickle
ep = pickle.load(open('env_pca.pkl', 'rb'))
slim = dict(pca=ep['pca'], thr=ep['thr'], d_all=ep['d_all'],
            E={k: {kk: vv for kk, vv in v.items() if kk != 'X'} for k, v in ep['E'].items()})
pickle.dump(slim, open('env_pca_slim.pkl', 'wb'))
