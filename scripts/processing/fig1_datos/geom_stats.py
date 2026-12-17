import pickle,numpy as np
from collections import Counter
g=pickle.load(open('geom_compare.pkl','rb'))
ov=sorted(set(g['ours'])&set(g['sizeo22']))
print(len(ov),ov)
def pool(ds,codes,key):
    return np.concatenate([np.concatenate([r[key] for r in g[ds][c]['rec']]) for c in codes])
for key in ['ang','bl','osio']:
    for ds in ['ours','sizeo22']:
        x=pool(ds,ov,key)
        print(key,ds,len(x),'mean %.2f sd %.3f p0.5 %.2f p99.5 %.2f min %.2f max %.2f'%(x.mean(),x.std(),*np.percentile(x,[0.5,99.5]),x.min(),x.max()))
# volume strain per topology relative to Si-ZEO22 median
print('\nV/T relative spread (per topology): ours vs sizeo22')
rows=[]
for c in ov:
    vo=np.array([r['vpt'] for r in g['ours'][c]['rec']]); vs=np.array([r['vpt'] for r in g['sizeo22'][c]['rec']])
    ref=np.median(vs)
    rows.append((c,(vo.min()/ref-1)*100,(vo.max()/ref-1)*100,(vs.min()/ref-1)*100,(vs.max()/ref-1)*100, vo.std()/ref*100, vs.std()/ref*100))
for r in rows: print('%s ours [%.1f, %.1f]%%  sizeo22 [%.1f, %.1f]%%  sd %.2f vs %.2f'%r)
a=np.array([r[1:] for r in rows]); print('mean range ours %.1f%% , sizeo22 %.1f%%'%((a[:,1]-a[:,0]).mean(),(a[:,3]-a[:,2]).mean()))
P=np.array([r['P'] for c in ov for r in g['ours'][c]['rec']]); print('ours P pct',np.percentile(P,[1,5,50,95,99]).round(2))
