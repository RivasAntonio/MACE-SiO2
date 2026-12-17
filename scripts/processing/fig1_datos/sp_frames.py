import re, numpy as np, pickle
from ase.io import iread
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
out=[]
for f in ['train','val','test']:
    for a in iread(f'{ROOT}/splits/{f}.xyz', index=':'):
        src=a.info.get('source','')
        if '/dir_SP_' not in src: continue
        m=re.search(r'SBU_([A-Za-z0-9-]+?)_r2scan',src); code=m.group(1)
        pm=re.search(r'pressure_(posit|negat)_([\d.]+)GPa',src); P=float(pm.group(2))*(1 if pm.group(1)=='posit' else -1)
        s=np.array(a.info['REF_stress'],float).reshape(3,3)
        nSi=a.get_chemical_symbols().count('Si')
        out.append(dict(split=f,code=code,P=P,src=src,step=int(a.info.get('ionic_step',-1)),n=len(a),nSi=nSi,E=a.info['REF_energy'],
                        Pin=-np.trace(s)/3*160.21766, V=a.get_volume(), fmax=np.abs(a.arrays['REF_forces']).max(), atoms=a))
print(len(out))
pickle.dump(out,open('sp_frames.pkl','wb'))
from collections import Counter
print(Counter((r['code']) for r in out))
print(Counter((r['P']) for r in out))
