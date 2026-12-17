import pickle,sys,random
sys.path.insert(0,'.')
from vsym import vertex_symbols
from collections import Counter, defaultdict
recs=pickle.load(open('ours_recs.pkl','rb'))
by=defaultdict(list)
for k,r in enumerate(recs): by[r['code']].append(k)
random.seed(0)
M={}; stab={}
for c,idx in by.items():
    pick=random.sample(idx,min(4,len(idx)))
    ms=[Counter(vertex_symbols(recs[i]['atoms']).values()) for i in pick]
    stab[c]=all(m==ms[0] for m in ms)
    M[c]=dict(motif=ms[0],nframes=len(idx),natoms=recs[pick[0]]['n'], nSi=sum(ms[0].values()))
    if not stab[c]: print('unstable motifs',c,[sum(1 for k in m if k[0]!=4) for m in ms], [len(m) for m in ms])
pickle.dump(M,open('ours_motifs.pkl','wb'))
for c,v in sorted(M.items(), key=lambda x:-x[1]['nframes']): print(c,v['nframes'],v['natoms'],v['nSi'],len(v['motif']))
