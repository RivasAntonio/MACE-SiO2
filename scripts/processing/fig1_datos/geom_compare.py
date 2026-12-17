import numpy as np, pickle, glob, os, random, json
from ase import Atoms
from ase.neighborlist import neighbor_list
from dscribe.descriptors import SOAP
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
soap=SOAP(species=['O','Si'], r_cut=6.0, n_max=8, l_max=6, sigma=0.5, periodic=True, sparse=False)
def geo(a):
    sym=np.array(a.get_chemical_symbols())
    i,j,D=neighbor_list('ijD',a,2.1)
    ang=[];bl=[]
    for o in np.where(sym=='O')[0]:
        m=(i==o)&(sym[j]=='Si'); v=D[m]
        bl+=list(np.linalg.norm(v,axis=1))
        if len(v)==2:
            c=np.dot(v[0],v[1])/np.linalg.norm(v[0])/np.linalg.norm(v[1]); ang.append(np.degrees(np.arccos(np.clip(c,-1,1))))
    # O-Si-O
    osio=[]
    for s in np.where(sym=='Si')[0]:
        m=(i==s)&(sym[j]=='O'); v=D[m]
        for x in range(len(v)):
            for y in range(x+1,len(v)):
                c=np.dot(v[x],v[y])/np.linalg.norm(v[x])/np.linalg.norm(v[y]); osio.append(np.degrees(np.arccos(np.clip(c,-1,1))))
    nSi=(sym=='Si').sum()
    return np.array(ang),np.array(bl),np.array(osio),a.get_volume()/nSi
random.seed(3)
ours=['AFI','AFX','AST','EAB','EZT','FER','GOO','HEU','IFR','ISV','ITE','ITW','IWR','LAU','LTA','MEL','MFI','MOR','OBW','PHI','RHO','STT','THO','WEI','CHA']
NPER=120; NSI=6
res={'sizeo22':{},'ours':{}}
# Si-ZEO22
# Only the 187 training topologies of Si-ZEO22 (sizeo22_split.json); the 31 test topologies are left out
# (pos.npz, a test topology, also carries wrong element labels).
SZDIR=ROOT+'/Si-ZEO22/data'
TRAIN={c.upper() for c in json.load(open('sizeo22_split.json'))['train']}
for f in sorted(glob.glob(SZDIR+'/*.npz')):
    code=os.path.basename(f)[:-4].upper()
    if code not in TRAIN: continue
    z=np.load(f); n=len(z['energies'])
    idx=sorted(random.sample(range(n),min(NPER,n)))
    rec=[]
    for k in idx:
        a=Atoms(symbols=list(z['symbols']),positions=z['positions'][k],cell=z['cells'][k],pbc=True)
        ang,bl,osio,vpt=geo(a)
        si=[q for q,s in enumerate(a.get_chemical_symbols()) if s=='Si']
        sel=random.sample(si,min(NSI,len(si)))
        rec.append(dict(ang=ang,bl=bl,osio=osio,vpt=vpt,E=float(z['energies'][k])/len(a),soap=soap.create(a,centers=sel)))
    res['sizeo22'][code]=dict(n=n,natoms=len(z['symbols']),rec=rec)
    print(code,n,len(z['symbols']),flush=True)
recs=pickle.load(open('ours_recs.pkl','rb'))
from collections import defaultdict
by=defaultdict(list)
for r in recs:
    if r['code'] in ours: by[r['code']].append(r)
for c,lst in by.items():
    pick=random.sample(lst,min(NPER,len(lst)))
    rec=[]
    for r in pick:
        a=r['atoms']; ang,bl,osio,vpt=geo(a)
        si=[q for q,s in enumerate(a.get_chemical_symbols()) if s=='Si']
        sel=random.sample(si,min(NSI,len(si)))
        rec.append(dict(ang=ang,bl=bl,osio=osio,vpt=vpt,P=r['P'],kind=r['kind'],PST=r['PST'],soap=soap.create(a,centers=sel)))
    res['ours'][c]=dict(n=len(lst),natoms=lst[0]['n'],rec=rec)
pickle.dump(res,open('geom_compare.pkl','wb'))
print('done')
