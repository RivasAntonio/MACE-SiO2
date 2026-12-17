import numpy as np
from collections import deque, Counter
from ase.neighborlist import neighbor_list
def tgraph(a, rcut=2.1):
    """Periodic T-T graph: Si-O-Si bridges. returns dict si -> list of (sj, offset)"""
    sym=np.array(a.get_chemical_symbols())
    i,j,S=neighbor_list('ijS',a,rcut)
    si=set(np.where(sym=='Si')[0])
    # O -> list of (Si, shift)
    Onb={}
    for a_,b_,s in zip(i,j,S):
        if sym[a_]=='O' and sym[b_]=='Si':
            Onb.setdefault(a_,[]).append((b_,tuple(s)))
    G={k:[] for k in si}
    for o,lst in Onb.items():
        if len(lst)!=2: continue
        (s1,t1),(s2,t2)=lst
        d=tuple(np.subtract(t2,t1))
        G[s1].append((s2,d)); G[s2].append((s1,tuple(-np.array(d))))
    return G
def shortest(G, start, goal, avoid, maxd=12):
    # BFS from (start,0) to (goal, goal_off) avoiding node 'avoid' at offset 0
    s0,o0=start; g,go=goal
    seen={(s0,o0)}; q=deque([(s0,o0,0)])
    while q:
        n,o,d=q.popleft()
        if d>=maxd: continue
        for m,dv in G[n]:
            o2=(o[0]+dv[0],o[1]+dv[1],o[2]+dv[2])
            if m==avoid[0] and o2==avoid[1]: continue
            if (m,o2)==(g,go): return d+1
            if (m,o2) not in seen:
                seen.add((m,o2)); q.append((m,o2,d+1))
    return None
def vertex_symbols(a, maxring=12):
    G=tgraph(a)
    out={}
    for t,nb in G.items():
        rings=[]
        for x in range(len(nb)):
            for y in range(x+1,len(nb)):
                (j,oj),(k,ok)=nb[x],nb[y]
                d=shortest(G,(j,oj),(k,ok),(t,(0,0,0)),maxd=maxring-2)
                rings.append(d+2 if d is not None else 99)
        out[t]=(len(nb),tuple(sorted(rings)))
    return out
