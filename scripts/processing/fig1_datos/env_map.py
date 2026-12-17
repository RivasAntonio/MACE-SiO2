import pickle,json,numpy as np,random
from ase import Atoms
from ase.neighborlist import neighbor_list
from dscribe.descriptors import SOAP
from sklearn.decomposition import PCA
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
soap=SOAP(species=['O','Si'], r_cut=6.0, n_max=8, l_max=6, sigma=0.5, periodic=True, sparse=False)
random.seed(5)
def local(a,centers):
    i,j,d=neighbor_list('ijd',a,6.0); sym=np.array(a.get_chemical_symbols())
    out=[]
    for c in centers:
        m=(i==c)&(sym[j]=='Si'); out.append(int(m.sum()))
    return out
E={}  # name -> dict(X, nSi6, label)
# IZA static S2
A=pickle.load(open('iza_atoms.pkl','rb')); cls=json.load(open('iza_class.json' if os.path.exists('iza_class.json') else '../izaweb/iza_class.json'))
S2=[c for c in A if cls.get(c) in ('pure_silica','alumino/borosilicate')]
X=[];n6=[];lab=[]
for c in S2:
    a=A[c]; si=[k for k,s in enumerate(a.get_chemical_symbols()) if s=='Si']
    sel=random.sample(si,min(12,len(si)))
    X.append(soap.create(a,centers=sel)); n6+=local(a,sel); lab+=[c]*len(sel)
E['iza']=dict(X=np.vstack(X),n6=np.array(n6),lab=np.array(lab))
# ours: all codes incl dense, 40 frames per code, 6 Si per frame
recs=pickle.load(open('ours_recs.pkl','rb'))
from collections import defaultdict
by=defaultdict(list)
for r in recs: by[r['code']].append(r)
X=[];n6=[];lab=[];P=[];vpt=[]
for c,lst in by.items():
    for r in random.sample(lst,min(40,len(lst))):
        a=r['atoms']; si=[k for k,s in enumerate(a.get_chemical_symbols()) if s=='Si']
        sel=random.sample(si,min(6,len(si)))
        X.append(soap.create(a,centers=sel)); n6+=local(a,sel); lab+=[c]*len(sel); P+=[r['P']]*len(sel)
E['ours']=dict(X=np.vstack(X),n6=np.array(n6),lab=np.array(lab),P=np.array(P))
# Si-ZEO22: from geom_compare (55 topologies), recompute n6 is costly; take 40 frames x 6 Si per topology
g=pickle.load(open('geom_compare.pkl','rb'))
X=[];lab=[]
for c,v in g['sizeo22'].items():
    for r in v['rec'][:40]:
        X.append(r['soap']); lab+=[c]*len(r['soap'])
E['sizeo22']=dict(X=np.vstack(X),lab=np.array(lab))
# MatPES SiO2: all Si
from ase.io import read
X=[];n6=[]
for a in read(ROOT+'/pretrain_replay/selected-zeolites_SiO2.xyz',':'):
    si=[k for k,s in enumerate(a.get_chemical_symbols()) if s=='Si']
    X.append(soap.create(a,centers=si)); n6+=local(a,si)
E['matpes']=dict(X=np.vstack(X),n6=np.array(n6))
for k,v in E.items():
    v['X']=v['X']/np.linalg.norm(v['X'],axis=1,keepdims=True); print(k,v['X'].shape)
pickle.dump(E,open('env_map.pkl','wb'))
