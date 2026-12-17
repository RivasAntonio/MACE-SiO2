import pickle,json,numpy as np,random
from collections import Counter
iza=pickle.load(open('iza_motifs.pkl','rb')); ours=pickle.load(open('ours_motifs.pkl','rb'))
cls=json.load(open('../izaweb/iza_class.json'))
S2=[c for c in iza if cls.get(c) in ('pure_silica','alumino/borosilicate')]
S1=[c for c in iza if cls.get(c)=='pure_silica']
def coarse(k): cn,r=k; return (cn,)+tuple(sum(1 for x in r if x==j) for j in (3,4,5))
def dist(counter_by_code, weights, level):
    D=Counter()
    for c,w in weights.items():
        for k,v in counter_by_code[c].items():
            D[k if level=='full' else coarse(k)]+=w*v
    return D
def hill(D):
    p=np.array(list(D.values()),float); p/=p.sum(); return np.exp(-(p*np.log(p)).sum())
for U,Uname in [(S2,'S2'),(S1,'S1')]:
  for level in ['full','coarse']:
    Uw={c:1.0 for c in U}   # per-T natural frequency over the universe (each topology's unit cell)
    UD=dist(iza,Uw,level); tot=sum(UD.values())
    types=sorted(UD,key=lambda k:UD[k])
    # rare set: rarest motif types accounting for 10% of universe T atoms
    acc=0; rare=set()
    for k in types:
        if acc+UD[k]<=0.10*tot: rare.add(k); acc+=UD[k]
    # ours: frames x motifs (zeolites only; dense phases not in IZA)
    od=Counter()
    for c,v in ours.items():
        code='HZF' if c=='ZEO-5' else c
        for k,n in v['motif'].items(): od[k if level=='full' else coarse(k)]+=v['nframes']*n
    zeo={k:v for k,v in od.items()}
    ototal=sum(od.values())
    cov=len(set(od)&set(UD))/len(UD); covr=len(set(od)&rare)/len(rare)
    share_rare=sum(v for k,v in od.items() if k in rare)/ototal
    print(f'[{Uname} {level}] U types {len(UD)} rare types {len(rare)} (10% of atoms); Hill U {hill(UD):.1f}')
    print(f'   ours: types {len(od)}, cover U {cov:.2f}, cover rare {covr:.2f}, share of atoms in rare {share_rare:.3f}, Hill {hill(od):.1f}')
    # null: random 27 topologies from U, sampled with equal frames per topology (natural per-T within)
    rs=[]
    for t in range(2000):
        pick=random.sample(U,27)
        D=dist(iza,{c:1.0/sum(iza[c].values()) * 1.0 for c in pick},level)  # equal frames/topology, per-atom within cell
        # but frames carry atoms; equal frames => weight per topology = 1 frame of the cell -> counts as is
        D=dist(iza,{c:1.0 for c in pick},level)
        tt=sum(D.values())
        rs.append((len(set(D)&set(UD))/len(UD), len(set(D)&rare)/len(rare), sum(v for k,v in D.items() if k in rare)/tt, hill(D)))
    rs=np.array(rs)
    print('   random27 (mean, 95%):', [f'{m:.2f} [{lo:.2f},{hi:.2f}]' for m,lo,hi in zip(rs.mean(0),np.percentile(rs,2.5,0),np.percentile(rs,97.5,0))])
    allD=dist(iza,{c:1.0 for c in U},level); 
    print('   all U topologies uniform frames: share rare', round(sum(v for k,v in allD.items() if k in rare)/sum(allD.values()),3),'Hill',round(hill(allD),1))
