import pickle,json,numpy as np,random
from sklearn.decomposition import PCA
X=pickle.load(open('soap_iza.pkl','rb')); A=pickle.load(open('iza_atoms.pkl','rb'))
cls=json.load(open('../izaweb/iza_class.json')); sp=json.load(open('sizeo22_split.json'))
S2=sorted([c for c in X if cls.get(c) in ('pure_silica','alumino/borosilicate')])
S1=sorted([c for c in X if cls.get(c)=='pure_silica'])
ours=['AFI','AFX','AST','EAB','EZT','FAU','FER','GOO','HEU','IFR','ISV','ITE','ITW','IWR','LAU','LTA','MEL','MFI','MOR','OBW','PHI','RHO','STT','THO','WEI','HZF','CHA']
SZ=[c for c in sp['train'] if c in X]
print('S2',len(S2),'S1',len(S1),'SZ train in CIF set',len(SZ))
print('S2 in SZ train', len(set(S2)&set(SZ)), ' S1 in SZ train', len(set(S1)&set(SZ)))
print('ours in S2',len(set(ours)&set(S2)),' ours in S1', len(set(ours)&set(S1)))
big=[c for c in S2 if len(A[c])>400]; print('S2 frameworks >400 atoms (excluded from Si-ZEO22):',len(big),big)
print('S2 not in SZ train:',sorted(set(S2)-set(SZ)))
# normalized vectors; distance
codes=sorted(X); V=np.array([X[c] for c in codes]); V/=np.linalg.norm(V,axis=1,keepdims=True)
# standardize across frameworks for distances (z-score) then PCA whiten?
mu=V.mean(0); sd=V.std(0)+1e-12
Z=(V-mu)/sd
pca=PCA(n_components=10).fit(Z[[codes.index(c) for c in S2]])
print('PCA var ratio',pca.explained_variance_ratio_.round(3), pca.explained_variance_ratio_[:10].sum().round(3))
P=pca.transform(Z)
idx={c:i for i,c in enumerate(codes)}
def cover_radius(sel, U, P):
    # max over U of min distance to sel (k-center objective), and mean
    Pu=P[[idx[c] for c in U]]; Ps=P[[idx[c] for c in sel]]
    d=np.linalg.norm(Pu[:,None,:]-Ps[None,:,:],axis=2).min(1)
    return d.max(), d.mean()
for U,name in [(S2,'S2'),(S1,'S1')]:
    o=[c for c in ours if c in X]
    print(name,'ours(all 27 as centers)',np.round(cover_radius(o,U,P),2))
    # random 27 from U
    rr=np.array([cover_radius(random.sample(U,27),U,P) for _ in range(2000)])
    print('   random27 from U: max %.2f [%.2f,%.2f], mean %.2f [%.2f,%.2f]'%(rr[:,0].mean(),*np.percentile(rr[:,0],[2.5,97.5]),rr[:,1].mean(),*np.percentile(rr[:,1],[2.5,97.5])))
    # percentile of ours mean distance within random
    om=cover_radius(o,U,P)[1]; print('   fraction of random27 with lower mean distance than ours: %.3f'%(rr[:,1]<om).mean())
    # greedy FPS 27 starting from most central
    Pu=P[[idx[c] for c in U]]
    sel=[int(np.argmin(np.linalg.norm(Pu-Pu.mean(0),axis=1)))]
    for _ in range(26):
        d=np.linalg.norm(Pu[:,None,:]-Pu[sel][None,:,:],axis=2).min(1); sel.append(int(np.argmax(d)))
    print('   FPS27',np.round(cover_radius([U[i] for i in sel],U,P),2))
    print('   SZ train',np.round(cover_radius([c for c in SZ],U,P),2))
    # equivalent random N giving same mean distance as ours
    for N in [27,40,60,80,100,120]:
        rr=np.array([cover_radius(random.sample(U,min(N,len(U))),U,P)[1] for _ in range(500)]); print('     random N=%d mean dist %.2f'%(N,rr.mean()))
pickle.dump(dict(codes=codes,P=P,pca=pca,mu=mu,sd=sd,S1=S1,S2=S2,SZ=SZ,ours=ours),open('fw_pca.pkl','wb'))
