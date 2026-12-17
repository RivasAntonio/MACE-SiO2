#!/usr/bin/env python3
"""Relax the r2SCAN+rVV10 compendium structures with a model, at the pressure of each DFT relaxation, so that energies
can be referenced to each method's own quartz (quartz_ref.py, Delta E and Delta H).

Compendium: structures_minimized_pressures.tar.gz (VASP 6.5.0/6.3.1, 500/1500 eV, PREC Accurate, KSPACING 0.5 -> Gamma,
ISIF 3, PSTRESS = target pressure; quartz included at the five pressures). The valid DFT entries are listed in
dataset_analysis/compendium_dft.csv (947: the four ESV runs have POSCAR order O,Si with POTCAR Si,O and are excluded,
and ZEO-5, coe, cri, tri at 0 GPa have no OUTCAR).

Protocol (as in the paper): start from the DFT CONTCAR, FrechetCellFilter with the scalar pressure, FIRE to
fmax = 0.005 eV/A, then RFO (maxstep 0.04 A) to fmax = 0.001 eV/A.

Usage (rubia, in Pressure_multihead; first time only:
    mkdir -p dataset_analysis/compendium && tar xzf structures_minimized_pressures.tar.gz -C dataset_analysis/compendium)
    python dataset_analysis/relax_compendium.py --model sio2        # also matpes, mp0, dp (see mmm_bench.py)
    python dataset_analysis/quartz_ref.py dataset_analysis/compendium_dft.csv dataset_analysis/compendium_sio2.csv ...
Output: dataset_analysis/compendium_<model>.csv (one row per structure; restartable).
"""
import argparse, csv, os, sys, time
from ase.io import read
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE, RFO
from ase.units import GPa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmm_bench import calculator, PATHS   # same model definitions as the MMM benchmark

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='sio2')
ap.add_argument('--path'); ap.add_argument('--head')
ap.add_argument('--mp0', default='medium')
ap.add_argument('--device', default='cuda')
ap.add_argument('--dir', default='dataset_analysis/compendium')
ap.add_argument('--dft', default='dataset_analysis/compendium_dft.csv')
ap.add_argument('--maxsteps', type=int, default=3000)
ap.add_argument('--only', help='comma-separated codes (quartz "qua" is always included)')
a = ap.parse_args()

pdir = lambda P: ('negat' if P < 0 else 'posit') + f'_{abs(P):05.2f}GPa'
todo = [(r['code'], float(r['P_GPa'])) for r in csv.DictReader(open(a.dft))]
if a.only:
    keep = set(a.only.split(',')) | {'qua'}
    todo = [t for t in todo if t[0] in keep]
out = f'dataset_analysis/compendium_{a.model}.csv'
done = set()
if os.path.exists(out):
    done = {(r['code'], float(r['P_GPa'])) for r in csv.DictReader(open(out))}
new = not os.path.exists(out)
fh = open(out, 'a', newline='')
w = csv.DictWriter(fh, fieldnames=['method', 'code', 'P_GPa', 'natoms', 'nSi', 'E_eV', 'V_A3', 'conv', 'nsteps', 'time_s'])
if new:
    w.writeheader()
calc = calculator(a)
todo.sort(key=lambda t: (t[0] != 'qua', t[1], t[0]))    # quartz first
for code, P in todo:
    if (code, P) in done:
        continue
    f = os.path.join(a.dir, pdir(P), code, 'CONTCAR')
    if not os.path.exists(f):
        print('missing', f, flush=True); continue
    at = read(f, format='vasp'); at.calc = calc
    nSi = int((at.numbers == 14).sum())
    t0 = time.time()
    flt = FrechetCellFilter(at, scalar_pressure=P * GPa)
    o1 = FIRE(flt, logfile=None); o1.run(fmax=0.005, steps=a.maxsteps)
    o2 = RFO(flt, maxstep=0.04, logfile=None); conv = o2.run(fmax=0.001, steps=a.maxsteps)
    w.writerow(dict(method=a.model, code=code, P_GPa=P, natoms=len(at), nSi=nSi, E_eV=at.get_potential_energy(),
                    V_A3=at.get_volume(), conv=bool(conv), nsteps=o1.nsteps + o2.nsteps, time_s=round(time.time() - t0, 1)))
    fh.flush()
    print(f'{code:6s} {P:+.1f} GPa  {o1.nsteps}+{o2.nsteps} steps  conv {conv}', flush=True)
