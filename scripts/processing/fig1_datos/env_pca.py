import pickle,numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
E=pickle.load(open('env_map.pkl','rb'))
rng=np.random.default_rng(0)
def sub(X,n): return X[rng.choice(len(X),min(n,len(X)),replace=False)]
fit=np.vstack([E['iza']['X'],sub(E['ours']['X'],1800),sub(E['sizeo22']['X'],1800),E['matpes']['X']])
pca=PCA(n_components=6).fit(fit)
print('var',pca.explained_variance_ratio_.round(3))
for k in E: E[k]['Y']=pca.transform(E[k]['X'])
for k in ['iza','ours','matpes']:
    for p in range(3):
        print(k,'corr PC%d vs nSi(6A) %.2f'%(p+1,np.corrcoef(E[k]['Y'][:,p],E[k]['n6'])[0,1]))
for k in E: print(k,'PC1 pct',np.percentile(E[k]['Y'][:,0],[1,50,99]).round(3),'PC2',np.percentile(E[k]['Y'][:,1],[1,50,99]).round(3))
# coverage of IZA static envs by each dataset (NN distance in full SOAP space)
for k in ['ours','sizeo22','matpes']:
    m=NearestNeighbors(n_neighbors=1).fit(E[k]['X']); d=m.kneighbors(E['iza']['X'])[0][:,0]
    print('IZA envs NN dist to',k,'median %.4f p90 %.4f'%(np.median(d),np.percentile(d,90)))
# mutual coverage ours vs sizeo22 (all topologies sampled)
a=sub(E['ours']['X'],4000); b=sub(E['sizeo22']['X'],4000)
def nnself(A): return NearestNeighbors(n_neighbors=2).fit(A).kneighbors(A)[0][:,1]
thr=np.percentile(np.concatenate([nnself(a),nnself(b)]),95)
dab=NearestNeighbors(n_neighbors=1).fit(E['sizeo22']['X']).kneighbors(a)[0][:,0]
dba=NearestNeighbors(n_neighbors=1).fit(E['ours']['X']).kneighbors(b)[0][:,0]
print('thr %.4f ours-not-in-SZ %.3f  SZ-not-in-ours %.3f'%(thr,(dab>thr).mean(),(dba>thr).mean()))
# which of ours are not covered: by code
lab=E['ours']['lab']; d_all=NearestNeighbors(n_neighbors=1).fit(E['sizeo22']['X']).kneighbors(E['ours']['X'])[0][:,0]
from collections import Counter
unc=Counter(lab[d_all>thr]); tot=Counter(lab)
print(sorted([(c, round(unc[c]/tot[c],2)) for c in tot], key=lambda x:-x[1]))
P=E['ours']['P']; print('uncovered frac vs P bins:',[(lo,hi,round(((d_all>thr)&(P>=lo)&(P<hi)).sum()/max(1,((P>=lo)&(P<hi)).sum()),2)) for lo,hi in [(-9,-1),(-1,-0.3),(-0.3,0.3),(0.3,1),(1,2),(2,20)]])
pickle.dump(dict(pca=pca,E=E,thr=thr,d_all=d_all),open('env_pca.pkl','wb'))
