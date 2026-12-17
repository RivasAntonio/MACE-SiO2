import pickle,numpy as np,json
sp=pickle.load(open('sp_frames.pkl','rb'))
eV2kJ=96.48533; GPaA3_eV=1/160.21766
d={}
for r in sp: d.setdefault(r['code'],{})[r['P']]=(r['E']/r['nSi'], r['V']/r['nSi'], r['Pin'])
def U0(code):
    x=d[code]
    if 0.0 in x: return x[0.0][0], 'SP 0 GPa'
    # integrate dU = -P dV from the SP closest to 0 GPa, with P(V) linear between the two lowest-|P| points
    ps=sorted(x, key=abs)[:2]
    (U1,V1,P1),(U2,V2,P2)=x[ps[0]],x[ps[1]]
    slope=(P2-P1)/(V2-V1); V0=V1-P1/slope
    dU=-0.5*P1*(V0-V1)*GPaA3_eV
    return U1+dU, f'from {ps[0]:+.1f} GPa (V0 by linear P(V) with {ps[1]:+.1f})'
Uq=U0('qua')[0]
# Experiment: Piccione et al. J. Phys. Chem. B 104, 10001 (2000), abstract (298 K, kJ/mol SiO2, with uncertainties);
# AFI and FER: Navrotsky et al. Chem. Rev. 109, 3885 (2009) as tabulated by Nasir et al. PCCP 2025 (no uncertainty given)
exp={'AST':(10.9,1.2),'CHA':(11.4,1.5),'IFR':(10.0,1.2),'ISV':(14.4,1.1),'ITE':(10.1,1.2),'MEL':(8.2,1.3),'MFI':(6.8,0.8),'STT':(9.2,1.2),
     'AFI':(7.2,None),'FER':(6.6,None)}
# Other calculations on the same frameworks (Nasir et al. Table 2): DFT column (Stacey, Quesne, Catlow 2023) and MACE-MP-0+D3
stacey={'AFI':10,'AST':12.7,'CHA':12.2,'IFR':10.3,'MEL':9.2,'MFI':8.3,'STT':11.4,'FER':9.6}
mp0d3={'AFI':10.5,'AST':13.8,'CHA':12.9,'IFR':10.2,'MEL':9.4,'MFI':8.5,'STT':11.4,'FER':10.0}
rows=[]
for c,(e,u) in exp.items():
    U,how=U0(c); dE=(U-Uq)*eV2kJ
    rows.append((c,dE,e,u,how))
    print(f'{c:4s} dE(r2SCAN+rVV10) = {dE:6.2f}  exp {e:5.1f}{"" if u is None else " ± %.1f"%u}  diff {dE-e:+5.2f}   [{how}]')
a=np.array([[r[1],r[2]] for r in rows]); err=a[:,0]-a[:,1]
print('N=%d  MSE %+.2f  MAE %.2f  SD(err) %.2f  r %.3f  MAE after removing mean offset %.2f'%(len(a),err.mean(),np.abs(err).mean(),err.std(ddof=1),np.corrcoef(a[:,0],a[:,1])[0,1],np.abs(err-err.mean()).mean()))
sub=[r for r in rows if r[0] in stacey]
for name,ref in [('Stacey2023 DFT',stacey),('MACE-MP-0+D3',mp0d3),('ours',None)]:
    v=np.array([(ref[r[0]] if ref else r[1]) - r[2] for r in sub])
    print('%-15s on %d common: MSE %+.2f MAE %.2f SD %.2f'%(name,len(v),v.mean(),np.abs(v).mean(),v.std(ddof=1)))
U,_=U0('coe'); print('coesite dE %.2f kJ/mol (exp in Nasir table 5.1)'%((U-Uq)*eV2kJ))
json.dump([dict(code=r[0],dE=r[1],exp=r[2],unc=r[3],how=r[4]) for r in rows],open('calorimetry.json','w'),indent=1)
# All zeolites in the DB at 0 GPa vs FD (for context)
fd=pickle.load(open('iza_fd.pkl','rb'))
allz=[(c,(U0(c)[0]-Uq)*eV2kJ, 1000/d[c].get(0.0,list(d[c].values())[0])[1]) for c in d if c not in ('qua','coe','PHI','ITW')]
json.dump(allz,open('dE_all.json','w'))
