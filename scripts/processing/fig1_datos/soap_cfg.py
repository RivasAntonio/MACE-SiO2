import pickle, numpy as np, random
from ase.io import read
from ase.geometry import get_distances
from dscribe.descriptors import SOAP
from ase.neighborlist import neighbor_list
soap=SOAP(species=['O','Si'], r_cut=6.0, n_max=8, l_max=6, sigma=0.5, periodic=True, average='inner', sparse=False)
def siosi(a):
    # Si-O-Si angles via O with two Si neighbours < 2.0 A
    i,j,D=neighbor_list('ijD',a,2.0)
    sym=np.array(a.get_chemical_symbols())
    ang=[]
    for o in np.where(sym=='O')[0]:
        m=(i==o)&(sym[j]=='Si')
        v=D[m]
        if len(v)==2:
            c=np.dot(v[0],v[1])/np.linalg.norm(v[0])/np.linalg.norm(v[1])
            ang.append(np.degrees(np.arccos(np.clip(c,-1,1))))
    return np.array(ang)
def desc(a):
    si=[k for k,s in enumerate(a.get_chemical_symbols()) if s=='Si']
    return soap.create(a,centers=si)
recs=pickle.load(open('ours_recs.pkl','rb'))
random.seed(1)
out=[]
for r in recs:
    a=r['atoms']
    ang=siosi(a)
    out.append(dict(code=r['code'],kind=r['kind'],FD=r['FD'],P=r['P'],E=r['E'],PST=r['PST'],n=r['n'],ang_mean=ang.mean() if len(ang) else np.nan,ang=ang,soap=desc(a)))
pickle.dump(out,open('ours_cfg.pkl','wb'))
# MatPES SiO2 and Si-O
for name,f in [('matpes_sio2','/mnt/user-data/uploads/Pressure_multihead/pretrain_replay/selected-zeolites_SiO2.xyz'),('matpes_sio','/mnt/user-data/uploads/Pressure_multihead/pretrain_replay/selected-zeolites.xyz')]:
    fr=read(f,':'); res=[]
    for a in fr:
        nSi=a.get_chemical_symbols().count('Si')
        s=a.info.get('MATPES_stress')
        P=np.nan
        if s is not None:
            s=np.array(s,float)
            P=-(s[0]+s[1]+s[2])/3*160.21766 if len(s) in (6,9) and len(s)==6 else -np.trace(s.reshape(3,3))/3*160.21766
        ang=siosi(a)
        res.append(dict(formula=a.info.get('formula'),ct=a.info.get('config_type'),n=len(a),FD=1000*nSi/a.get_volume() if nSi else np.nan,P=P,ang=ang,ang_mean=ang.mean() if len(ang) else np.nan,soap=desc(a) if nSi else None, E=a.info.get('MATPES_energy')/len(a)))
    pickle.dump(res,open(name+'.pkl','wb')); print(name,len(res))
