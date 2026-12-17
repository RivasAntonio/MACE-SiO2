import pickle,sys,json
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
sys.path.insert(0,'.')
from vsym import vertex_symbols
from collections import Counter
d=pickle.load(open('iza_atoms.pkl','rb'))
cls=json.load(open('iza_class.json' if os.path.exists('iza_class.json') else '../izaweb/iza_class.json'))
M={}
for c,a in d.items():
    v=vertex_symbols(a)
    M[c]=Counter(v.values())
pickle.dump(M,open('iza_motifs.pkl','wb'))
def coarse(vs):
    cn,r=vs
    return (cn,)+tuple(sum(1 for x in r if x==k) for k in (3,4,5))
S2=[c for c in d if cls.get(c) in ('pure_silica','alumino/borosilicate')]
S1=[c for c in d if cls.get(c)=='pure_silica']
print(len(S2),len(S1))
for name,S in [('S2',S2),('S1',S1),('ALL',list(d))]:
    full=Counter(); co=Counter()
    for c in S:
        for k,v in M[c].items(): full[k]+=v; co[coarse(k)]+=v
    print(name,'atoms',sum(full.values()),'unique full',len(full),'unique coarse',len(co))
    print(co.most_common(12))
bad=[c for c in d if any(k[0]!=4 for k in M[c])]; print('non-4-connected',bad)
