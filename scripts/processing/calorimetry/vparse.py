import re,numpy as np
def vparse(f):
    t=open(f,errors='ignore').read()
    r={}
    inc=re.search(r'<incar>(.*?)</incar>',t,re.S); inc=inc.group(1) if inc else ''
    for k in ['ENCUT','ENAUG','PREC','GGA','METAGGA','LUSE_VDW','BPARAM','IVDW','ISIF','IBRION','NSW','PSTRESS','KSPACING','EDIFF','ISMEAR','SIGMA','LASPH','LREAL','ALGO','ADDGRID','LCHIMAG','LEPSILON','NELM','IVDW_NL','LMIXTAU']:
        m=re.search(r'name="%s">\s*([^<]*)<'%k,inc); r[k]=m.group(1).strip() if m else ''
    kp=re.search(r'<kpoints>(.*?)</kpoints>',t,re.S); kp=kp.group(1) if kp else ''
    g=re.search(r'<generation param="([^"]+)"',kp); r['kgen']=g.group(1) if g else ''
    dv=re.search(r'<v type="int" name="divisions">([^<]*)</v>',kp); r['kdiv']=' '.join(dv.group(1).split()) if dv else ''
    r['nkpts']=len(re.findall(r'<v>',re.search(r'<varray name="kpointlist" >(.*?)</varray>',kp,re.S).group(1))) if 'kpointlist' in kp else -1
    gen=re.search(r'<i name="version"[^>]*>\s*([^<]*)<',t); r['vasp']=gen.group(1).strip() if gen else ''
    atoms=re.findall(r'<rc><c>\s*(\w+)\s*</c><c>\s*\d+\s*</c></rc>',t)
    r['natoms']=len(atoms); r['nSi']=atoms.count('Si')
    calcs=t.split('<calculation>')[1:]
    r['nion']=len(calcs)
    if calcs:
        c=calcs[-1]
        e=re.findall(r'<i name="e_0_energy">\s*([-\d.Ee+]+)',c); r['E0']=float(e[-1]) if e else np.nan
        ef=re.findall(r'<i name="e_fr_energy">\s*([-\d.Ee+]+)',c); r['Efr']=float(ef[-1]) if ef else np.nan
        b=re.findall(r'<varray name="basis" >(.*?)</varray>',c,re.S)
        if b:
            B=np.array([[float(x) for x in l.split()] for l in re.findall(r'<v>([^<]*)</v>',b[-1])]); r['V']=abs(np.linalg.det(B)); r['cell']=B
        s=re.findall(r'<varray name="stress" >(.*?)</varray>',c,re.S)
        if s:
            S=np.array([[float(x) for x in l.split()] for l in re.findall(r'<v>([^<]*)</v>',s[-1])]); r['P_kB']=np.trace(S)/3
        fo=re.findall(r'<varray name="forces" >(.*?)</varray>',c,re.S)
        if fo:
            F=np.array([[float(x) for x in l.split()] for l in re.findall(r'<v>([^<]*)</v>',fo[-1])]); r['fmax']=np.abs(F).max()
        pos=re.findall(r'<varray name="positions" >(.*?)</varray>',c,re.S)
        if pos: r['frac']=np.array([[float(x) for x in l.split()] for l in re.findall(r'<v>([^<]*)</v>',pos[-1])])
    r['species']=atoms
    r['complete']='</modeling>' in t[-300:]
    return r
