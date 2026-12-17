import pickle,numpy as np,random
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
g=pickle.load(open('geom_compare.pkl','rb'))
ov=sorted(set(g['ours'])&set(g['sizeo22']))
def envs(ds,codes):
    X=[];lab=[]
    for c in codes:
        for r in g[ds][c]['rec']:
            X.append(r['soap']); lab+= [c]*len(r['soap'])
    X=np.vstack(X); X/=np.linalg.norm(X,axis=1,keepdims=True); return X,np.array(lab)
Xo,lo=envs('ours',ov); Xs,ls=envs('sizeo22',ov)
print(Xo.shape,Xs.shape)
rng=np.random.default_rng(0)
def vendi(X,q=1):
    K=X@X.T; K=K**2   # zeta=2 kernel, normalized vectors -> K_ii=1
    w=np.linalg.eigvalsh(K/len(X)); w=w[w>1e-12]
    return float(np.exp(-(w*np.log(w)).sum()))
N=3000
vo=[vendi(Xo[rng.choice(len(Xo),N,replace=False)]) for _ in range(5)]
vs=[vendi(Xs[rng.choice(len(Xs),N,replace=False)]) for _ in range(5)]
print('Vendi (zeta=2) ours %.2f +- %.2f   sizeo22 %.2f +- %.2f'%(np.mean(vo),np.std(vo),np.mean(vs),np.std(vs)))
# per-topology Vendi at equal N
pt=[]
for c in ov:
    a=Xo[lo==c]; b=Xs[ls==c]; n=min(len(a),len(b),600)
    pt.append((c,vendi(a[rng.choice(len(a),n,replace=False)]),vendi(b[rng.choice(len(b),n,replace=False)])))
for p in pt: print('%s ours %.3f sizeo22 %.3f'%p)
print('topologies where ours more diverse:',sum(1 for p in pt if p[1]>p[2]),'/',len(pt))
# cross coverage: distance thresholds from within-set NN
def nn(A,B):
    m=NearestNeighbors(n_neighbors=1).fit(B); return m.kneighbors(A)[0][:,0]
sa=Xo[rng.choice(len(Xo),N,replace=False)]; sb=Xs[rng.choice(len(Xs),N,replace=False)]
# within-set NN distances (leave-self-out)
def nn_self(A):
    m=NearestNeighbors(n_neighbors=2).fit(A); return m.kneighbors(A)[0][:,1]
thr=np.percentile(np.concatenate([nn_self(sa),nn_self(sb)]),95)
d_ab=nn(sa,Xs); d_ba=nn(sb,Xo)
print('threshold %.4f; fraction of ours not covered by Si-ZEO22: %.3f ; fraction of Si-ZEO22 not covered by ours: %.3f'%(thr,(d_ab>thr).mean(),(d_ba>thr).mean()))
pca=PCA(n_components=5).fit(np.vstack([Xo,Xs]))
print('PCA var',pca.explained_variance_ratio_.round(3))
pickle.dump(dict(pca=pca,Xo=Xo,lo=lo,Xs=Xs,ls=ls,vendi=(vo,vs),pt=pt,thr=thr,cov=((d_ab>thr).mean(),(d_ba>thr).mean())),open('soap_div.pkl','wb'))
