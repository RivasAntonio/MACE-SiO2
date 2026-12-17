import sys
from pathlib import Path
_SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))
from drive_paths import DATA_DIR, FIGURES_DIR
_S20_DATA = DATA_DIR / 'S20_calorimetry'
import json,pickle,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.6, 'axes.spines.top': True, 'axes.spines.right': True,
    'axes.grid': False, 'grid.color': '0.92', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
})
C_OURS='#ff7f0e'; C_DENSE='#8c564b'; INK='#222222'; MUTED='#666666'
rows=json.load(open(_S20_DATA / 'calorimetry.json')); sp=pickle.load(open(_S20_DATA / 'sp_frames.pkl','rb')); res=pickle.load(open(_S20_DATA / 'xml_parsed.pkl','rb'))
fd={r['code']:1000*r['nSi']/r['V'] for r in sp if r['P']==0.0}
kJ=96.48533; Eq=[r['E']/r['nSi'] for r in sp if r['code']=='qua' and r['P']==0.0][0]
tri=[r for n,r in res.items() if 'SBU_tri_r2scan_pressure_posit_00.00GPa' in n and n.startswith('Sequential_ML__dir_SP')][0]
dense=[('coesite',(fd['coe']),( [r['E']/r['nSi'] for r in sp if r['code']=='coe' and r['P']==0.0][0]-Eq)*kJ,5.1),
       ('tridymite',1000*tri['nSi']/tri['V'],(tri['E0']/tri['nSi']-Eq)*kJ,5.3)]
# alpha-cristobalite: r2SCAN+rVV10 relaxation at 0 GPa (cri_relax/, run on the cluster); exp. 2.64 kJ/mol (Nasir table)
import os
from ase.io import read as aread
for f in [str(_S20_DATA / 'cri_relax/P00.00GPa/vasprun_2.xml'), str(_S20_DATA / 'cri_relax/P00.00GPa/vasprun_1.xml')]:
    if os.path.exists(f):
        a=aread(f,index=-1,format='vasp-xml'); n=int((a.numbers==14).sum())
        dense.append(('cristobalite',1000*n/a.get_volume(),(a.get_potential_energy(force_consistent=False)/n-Eq)*kJ,2.64)); break
for r in rows: r['FD']=fd[r['code']] if r['code'] in fd else None
# AST and ITE have no 0 GPa SP: FD from closest SP
for r in rows:
    if r['FD'] is None:
        c=[x for x in sp if x['code']==r['code']]; c.sort(key=lambda x:abs(x['P'])); r['FD']=1000*c[0]['nSi']/c[0]['V']
stacey={'AFI':10,'AST':12.7,'CHA':12.2,'IFR':10.3,'MEL':9.2,'MFI':8.3,'STT':11.4,'FER':9.6}
mp0d3={'AFI':10.5,'AST':13.8,'CHA':12.9,'IFR':10.2,'MEL':9.4,'MFI':8.5,'STT':11.4,'FER':10.0}
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,3.4)); fig.subplots_adjust(left=0.08,right=0.985,bottom=0.14,top=0.94,wspace=0.28)
# (a) parity
lim=(0,16); ax.plot(lim,lim,color=MUTED,lw=0.6,ls='--')
err=np.array([r['dE']-r['exp'] for r in rows]); off=err.mean()
ax.plot([0,13],[off,13+off],color=C_OURS,lw=0.6,ls=':')
lab={'FER':(-0.95,0.15),'AFI':(-0.15,0.3),'MFI':(0.2,-0.45),'ITE':(-2.25,-0.1),'IFR':(0.25,-0.65),'MEL':(0.2,0.2)}
for r in rows:
    ax.errorbar(r['exp'],r['dE'],xerr=r['unc'] or 0,fmt='o',ms=5,mfc=C_OURS,mec='white',mew=0.6,ecolor=C_OURS,elinewidth=0.6,capsize=1.5,zorder=3)
    dx,dy=lab.get(r['code'],(0.18,0.18)); ax.text(r['exp']+dx,r['dE']+dy,r['code'],fontsize=5.6,color=INK)
xs=[r['exp'] for r in rows if r['code'] in stacey]
ax.scatter(xs,[stacey[r['code']] for r in rows if r['code'] in stacey],s=14,marker='s',facecolor='none',edgecolor='#555555',lw=0.6,zorder=2,label='PBE-D3, Stacey et al. (2023)')
ax.scatter(xs,[mp0d3[r['code']] for r in rows if r['code'] in mp0d3],s=16,marker='^',facecolor='none',edgecolor='#2ca02c',lw=0.6,zorder=2,label='MACE-MP-0+D3, Nasir et al. (2025)')
# r2SCAN without rVV10 (dft_shift/novdw, 700/1400 eV) with alpha-quartz without rVV10 as reference.
# cristobalite: converged; tridymite: last ionic step before the numerical failure of VASP (step 42); coesite: two passes,
# 3.6-3.8 kJ/mol because of energy jumps at fixed geometry (3.7 +- 0.2); CHA: converged (5.97); AFI: second pass
# restarted from step 45 after the power cut of 9 Dec 2026 (fresh basis): 4.71 kJ/mol, stable to 0.003 kJ/mol over
# seven ionic steps, volume 2677.2-2677.8 A^3 (the 4.91 of the first pass, step 40, used the plane-wave basis of the
# starting rVV10 cell, 2.2% smaller). Final (10 Dec 2026): pass 1 ended at step 45 (forces < 0.005 eV/A), pass 2 with a fresh
# basis converged in one step: E0 = -1429.45412 eV, 4.67 kJ/mol, V = 2685.17 A^3 (FD 17.88).
# Second number: framework density (T/1000 A^3) of the structure relaxed without rVV10 (CONTCAR; tridymite: XDATCAR
# frame of step 42), used in panel b so that each point sits at the density of its own relaxed structure.
# tridymite without rVV10 dropped on 10 Dec 2026 (last step before a VASP failure, not converged; not rerun).
novdw={'cristobalite':(1.85,23.48),'coesite':(3.7,29.16)}
novdw_zeo={'CHA':(5.97,15.18,True),'AFI':(4.67,17.88,True)}      # value, FD, final?
FD_QZ_NOVDW=26.47                                                  # alpha-quartz without rVV10 (qua_prim/CONTCAR)
COE_LO=3.1   # Hemingway et al. 1998 (DfH coesite -907.6 +- 1.4) with CODATA quartz (-910.7 +- 1.0)
for name,f,dE,ex in dense:
    xe=[[ex-COE_LO],[0]] if name=='coesite' else None
    ax.errorbar([ex],[dE],xerr=xe,fmt='D',ms=5,mfc=C_DENSE,mec='white',mew=0.6,ecolor=C_DENSE,elinewidth=0.6,capsize=1.5,zorder=3)
    if name in novdw:
        ax.plot([ex,ex],[dE,novdw[name][0]],color=C_DENSE,lw=0.5,ls=':',zorder=2)
        ax.errorbar([ex],[novdw[name][0]],xerr=xe,fmt='D',ms=5,mfc='none',mec=C_DENSE,mew=0.8,ecolor=C_DENSE,elinewidth=0.6,capsize=1.5,zorder=3)
    ax.text(ex+0.25,dE-0.1,name,fontsize=5.6,color=INK)
for r in rows:
    if r['code'] in novdw_zeo:
        v,_,ok=novdw_zeo[r['code']]
        ax.plot([r['exp'],r['exp']],[r['dE'],v],color=C_OURS,lw=0.5,ls=':',zorder=2,alpha=1 if ok else 0.5)
        ax.scatter([r['exp']],[v],s=24,facecolor='white',edgecolor=C_OURS,lw=0.9,zorder=3,alpha=1 if ok else 0.45)
ax.scatter([0],[0],s=26,marker='D',facecolor='white',edgecolor=INK,lw=0.7,zorder=4); ax.text(0.3,0.25,r'$\alpha$-quartz (reference)',fontsize=5.6,color=INK)
ax.scatter([],[],s=25,color=C_OURS,label='r$^2$SCAN+rVV10, zeolites'); ax.scatter([],[],s=22,marker='D',color=C_DENSE,label='r$^2$SCAN+rVV10, polymorphs')
ax.scatter([],[],s=22,facecolor='white',edgecolor=C_OURS,lw=0.9,label='r$^2$SCAN without rVV10, zeolites')
ax.scatter([],[],s=22,marker='D',facecolor='none',edgecolor=C_DENSE,lw=0.8,label='r$^2$SCAN without rVV10, polymorphs')
ax.set_xlim(-0.5,17); ax.set_ylim(-0.5,23); ax.set_xlabel(r'experimental $\Delta H$ vs $\alpha$-quartz (kJ/mol SiO$_2$)'); ax.set_ylabel(r'calculated $\Delta E$ vs $\alpha$-quartz (kJ/mol SiO$_2$)')
h,l=ax.get_legend_handles_labels(); o=[2,3,0,4,5,1]   # columns: with rVV10 + PBE-D3 | without rVV10 + MACE-MP-0+D3
ax.legend([h[i] for i in o],[l[i] for i in o],ncol=2,loc='upper left',bbox_to_anchor=(0.0,0.87),frameon=False,fontsize=5.2,handletextpad=0.3,columnspacing=0.8)
ax.text(0.03,0.97,f'zeolites: shift {off:+.1f}, r = {np.corrcoef([r["dE"] for r in rows],[r["exp"] for r in rows])[0,1]:.2f}\nMAE after shift {np.abs(err-off).mean():.1f} kJ/mol',transform=ax.transAxes,ha='left',va='top',fontsize=5.8,color=INK)
ax.text(-0.17,1.0,'a',transform=ax.transAxes,fontweight='bold',fontsize=9)
# (b) error vs FD
labb={'AFI':(-0.95,0.1),'MEL':(-0.95,0.08),'IFR':(-0.35,-0.42)}
for r in rows:
    bx.scatter(r['FD'],r['dE']-r['exp'],s=24,color=C_OURS,edgecolor='white',lw=0.6,zorder=3)
    dx,dy=labb.get(r['code'],(0.15,0.08)); bx.text(r['FD']+dx,r['dE']-r['exp']+dy,r['code'],fontsize=5.4,color=INK)
for name,f,dE,ex in dense:
    ye=[[0],[ex-COE_LO]] if name=='coesite' else None
    bx.errorbar([f],[dE-ex],yerr=ye,fmt='D',ms=5,mfc=C_DENSE,mec='white',mew=0.6,ecolor=C_DENSE,elinewidth=0.6,capsize=1.5,zorder=3)
    if name in novdw:
        v,fn=novdw[name]
        bx.plot([f,fn],[dE-ex,v-ex],color=C_DENSE,lw=0.5,ls=':',zorder=2)
        bx.errorbar([fn],[v-ex],yerr=ye,fmt='D',ms=5,mfc='none',mec=C_DENSE,mew=0.8,ecolor=C_DENSE,elinewidth=0.6,capsize=1.5,zorder=3)
    bx.text(f+0.2,dE-ex+0.1,name,fontsize=5.4,color=INK)
for r in rows:
    if r['code'] in novdw_zeo:
        v,fn,ok=novdw_zeo[r['code']]
        bx.plot([r['FD'],fn],[r['dE']-r['exp'],v-r['exp']],color=C_OURS,lw=0.5,ls=':',zorder=2,alpha=1 if ok else 0.5)
        bx.scatter([fn],[v-r['exp']],s=22,facecolor='white',edgecolor=C_OURS,lw=0.9,zorder=3,alpha=1 if ok else 0.45)
bx.scatter([fd['qua']],[0],s=26,marker='D',facecolor=INK,edgecolor=INK,lw=0.7,zorder=4)
bx.scatter([FD_QZ_NOVDW],[0],s=26,marker='D',facecolor='white',edgecolor=INK,lw=0.7,zorder=4)
FD_QZ_EXP=1000/37.669        # alpha-quartz at room temperature, a = 4.9134, c = 5.4052 A (as V_QUARTZ_EXP in mmm_bench.py)
bx.axhline(0,color=MUTED,lw=0.6,ls='--'); bx.axvline(FD_QZ_EXP,color=MUTED,lw=0.5,ls=':')
bx.text(FD_QZ_EXP-0.2,4.9,r'$\alpha$-quartz, exp.',fontsize=5.6,color=MUTED,ha='right')
bx.text(0.5*(fd['qua']+FD_QZ_NOVDW),-0.75,r'$\alpha$-quartz',fontsize=5.6,color=INK,ha='center')
bx.set_xlabel('framework density (T/1000 Å$^3$)'); bx.set_ylabel(r'$\Delta E-\Delta H_\mathrm{exp}$ (kJ/mol SiO$_2$)')
bx.set_xlim(14,31); bx.set_ylim(-6,5.5); bx.text(-0.17,1.0,'b',transform=bx.transAxes,fontweight='bold',fontsize=9)
_out = str(FIGURES_DIR / 'S20_dft_vs_calorimetry')
fig.savefig(_out + '.pdf'); fig.savefig(_out + '.png', dpi=300)
print([(n,round(f,1),round(d,2),e) for n,f,d,e in dense])
