import pickle,json,numpy as np,random
from sklearn.decomposition import PCA
X=pickle.load(open('soap_iza.pkl','rb'))
f=pickle.load(open('fw_pca.pkl','rb')); S1,S2,SZ,ours=f['S1'],f['S2'],f['SZ'],f['ours']
codes=sorted(X); V=np.array([X[c] for c in codes]); V/=np.linalg.norm(V,axis=1,keepdims=True); idx={c:i for i,c in enumerate(codes)}
K=(V@V.T)
random.seed(11)
for zeta in [1,2,4]:
  D=np.sqrt(np.clip(2-2*K**zeta,0,None))
  for U,name in [(S2,'S2'),(S1,'S1')]:
    def score(sel):
        rest=[c for c in U if c not in sel]
        d=D[np.ix_([idx[c] for c in rest],[idx[c] for c in sel])].min(1)
        return d.mean(), np.percentile(d,90)
    o=score(ours)
    rr=np.array([score(random.sample(U,27)) for _ in range(2000)])
    # also random 27 from all IZA (any composition), like ours includes non-silicates
    ra=np.array([score(random.sample(codes,27)) for _ in range(2000)])
    print(f'zeta={zeta} {name}: ours mean {o[0]:.4f} p90 {o[1]:.4f} | random27(U) mean {rr[:,0].mean():.4f} p90 {rr[:,1].mean():.4f} frac better than ours {(rr[:,0]<o[0]).mean():.2f} | random27(all IZA) frac better {(ra[:,0]<o[0]).mean():.2f} | SZ {score(SZ)[0]:.4f}')
