import numpy as np, re, pickle, collections
from ase.io import iread
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
recs=[]
for f in ['val','test']:
    for a in iread(f'{ROOT}/splits/{f}.xyz', index=':'):
        src=a.info.get('source','')
        m=re.search(r'SBU_([A-Za-z0-9-]+?)_r2scan',src) or re.search(r'SBU_([A-Za-z0-9-]+)_',src)
        code=m.group(1) if m else 'UNK'
        kind=src.split('/')[-1].split('_Set')[0].replace('dir_','')
        s=a.info.get('REF_stress')
        s=np.array(s,float).reshape(3,3) if s is not None else None
        P=-np.trace(s)/3*160.21766 if s is not None else np.nan
        nSi=a.get_chemical_symbols().count('Si')
        recs.append(dict(split=f,code=code,kind=kind,src=src,n=len(a),FD=1000*nSi/a.get_volume(),P=P,E=a.info['REF_energy']/len(a),PST=a.info.get('PSTRESS_kbar',np.nan),atoms=a))
print(len(recs))
c=collections.Counter((r['code']) for r in recs); print(c)
k=collections.Counter((r['kind']) for r in recs); print(k)
pickle.dump(recs,open('ours_recs.pkl','wb'))
