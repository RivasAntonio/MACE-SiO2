import glob, os, warnings, pickle, numpy as np
from ase.io import read
import os
# Raw data: Pressure_multihead folder (on rubia ~/simul/mace/Pressure_multihead); set PM_ROOT to change it.
ROOT=os.environ.get('PM_ROOT','/mnt/user-data/uploads/Pressure_multihead')
warnings.filterwarnings("ignore")

def expand_by_symops(f):
    """Fallback for CIFs whose space-group setting ASE does not know (NJW, 'P 1 21/n 1'):
    applies the symmetry operators listed in the CIF and removes duplicate positions."""
    from ase import Atoms
    from ase.io.cif import read_cif
    blk = next(__import__('ase.io.cif', fromlist=['parse_cif']).parse_cif(f))
    tags = blk[1] if isinstance(blk, tuple) else blk
    ops = tags['_symmetry_equiv_pos_as_xyz']
    cell = [tags['_cell_length_a'], tags['_cell_length_b'], tags['_cell_length_c'],
            tags['_cell_angle_alpha'], tags['_cell_angle_beta'], tags['_cell_angle_gamma']]
    sym = tags['_atom_site_type_symbol']
    xyz = np.array([tags['_atom_site_fract_x'], tags['_atom_site_fract_y'], tags['_atom_site_fract_z']], float).T
    syms, pos = [], []
    for s, p in zip(sym, xyz):
        for op in ops:
            x, y, z = p
            q = np.array([eval(e, {}, dict(x=x, y=y, z=z)) for e in op.lower().replace(' ', '').split(',')]) % 1.0
            if any(np.allclose(((q - r + 0.5) % 1.0) - 0.5, 0, atol=1e-3) for r in pos): continue
            syms.append(s); pos.append(q)
    return Atoms(symbols=syms, scaled_positions=pos, cell=cell, pbc=True)
out={}
bad=[]
for f in sorted(glob.glob(ROOT+'/iza/*.cif')):
    code=os.path.basename(f)[:-4]
    try:
        try:
            a=read(f)
        except Exception as e:
            if 'spacegroup' not in str(e): raise
            a=expand_by_symops(f)   # NJW
        sym=a.get_chemical_symbols()
        nSi=sym.count('Si'); nO=sym.count('O')
        if nO!=2*nSi or len(a)!=nSi+nO:
            bad.append((code,'stoich',nSi,nO)); 
        # min distance check
        from ase.neighborlist import neighbor_list
        i,j,d=neighbor_list('ijd',a,1.0)
        if len(d)>0: bad.append((code,'overlap',len(d)))
        out[code]=a
    except Exception as e:
        bad.append((code,str(e)[:80]))
print(len(out),'read'); print(bad)
pickle.dump(out,open('iza_atoms.pkl','wb'))
fd={c:1000*sum(np.array(a.get_chemical_symbols())=='Si')/a.get_volume() for c,a in out.items()}
pickle.dump(fd,open('iza_fd.pkl','wb'))
print(sorted(fd.items(),key=lambda x:x[1])[:5], sorted(fd.items(),key=lambda x:x[1])[-5:])
print('natoms max',max((len(a),c) for c,a in out.items()))
