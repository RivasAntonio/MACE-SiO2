import pickle,json,numpy as np,random,sys
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
sys.path.insert(0,'.')
from collections import Counter
from vsym import vertex_symbols
iza=pickle.load(open('iza_motifs.pkl','rb')); ours=pickle.load(open('ours_motifs.pkl','rb'))
cls=json.load(open('iza_class.json' if os.path.exists('iza_class.json') else '../izaweb/iza_class.json')); sp=json.load(open('sizeo22_split.json'))
S2=[c for c in iza if cls.get(c) in ('pure_silica','alumino/borosilicate')]
def coarse(k): cn,r=k; return (cn,)+tuple(sum(1 for x in r if x==j) for j in (3,4,5))
def hill(D):
    p=np.array([v for v in D.values() if v>0],float); p/=p.sum(); return float(np.exp(-(p*np.log(p)).sum()))
def agg(weights, src, level):
    D=Counter()
    for c,w in weights.items():
        for k,v in src[c].items(): D[k if level=='full' else coarse(k)]+=w*v
    return D
# MatPES motifs
mp=[]
from ase.io import read
for a in read(ROOT+'/pretrain_replay/selected-zeolites_SiO2.xyz',':'):
    v=vertex_symbols(a); mp.append(Counter(v.values()))
pickle.dump(mp,open('matpes_motifs.pkl','wb'))
out={}
for wmode in ['per_T','per_topology']:
  for level in ['full','coarse']:
    w={c:(1.0 if wmode=='per_T' else 1.0/sum(iza[c].values())) for c in S2}
    UD=agg(w,iza,level); tot=sum(UD.values())
    acc=0; rare=set()
    for k in sorted(UD,key=lambda k:UD[k]):
        if acc+UD[k]<=0.10*tot: rare.add(k); acc+=UD[k]
    common=set(UD)-rare
    def stats(D):
        t=sum(D.values())
        return dict(rare=sum(v for k,v in D.items() if k in rare)/t, out=sum(v for k,v in D.items() if k not in UD)/t,
                    cover=len(set(D)&set(UD))/len(UD), cover_rare=len(set(D)&rare)/len(rare), hill=hill(D), types=len(D))
    # Si-ZEO22: training sizes x IZA cell motifs (BEA, STO not in CIF set)
    szw={c:float(n) for c,n in sp['train'].items() if c in iza}
    SZ=agg(szw,iza,level)
    # ours (zeolites + dense) frames x motifs; dense phases are outside IZA
    OD=Counter()
    for c,v in ours.items():
        for k,n in v['motif'].items(): OD[k if level=='full' else coarse(k)]+=v['nframes']*n
    # MatPES SiO2: only 4-connected T sites counted for motif; others counted as 'out'
    MD=Counter()
    for m in mp:
        for k,n in m.items(): MD[k if level=='full' else coarse(k)]+=n
    r=dict(U=stats(UD),sizeo22=stats(SZ),ours=stats(OD),matpes=stats(MD),nrare=len(rare),nU=len(UD),hillU=hill(UD))
    out[(wmode,level)]=r
    print(wmode,level,'U types',len(UD),'rare types',len(rare))
    for k in ['U','sizeo22','ours','matpes']: print('   ',k,{a:round(b,3) for a,b in r[k].items()})
pickle.dump(out,open('motif_summary.pkl','wb'))
# which rare coarse motifs (per_T) does ours contain, with examples
w={c:1.0 for c in S2}; UD=agg(w,iza,'coarse'); tot=sum(UD.values())
acc=0; rare=[]
for k in sorted(UD,key=lambda k:UD[k]):
    if acc+UD[k]<=0.10*tot: rare.append(k); acc+=UD[k]
for k in rare:
    ex=[c for c in S2 if any(coarse(m)==k for m in iza[c])][:6]
    print(k, round(UD[k]/tot,4), ex)
