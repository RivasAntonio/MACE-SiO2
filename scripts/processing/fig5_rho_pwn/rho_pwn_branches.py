#!/usr/bin/env python3
"""Two-branch pressure scans of RHO (G1, 144 atoms) and PWN (G2, 720 atoms) with the potentials, for the RHO/PWN figure
of borrador_unico (panels a-d: volume of both forms and enthalpy of the collapsed form minus the centric one).

  up    compression of the centric form: start from the DFT centric structure (RHO: single point of the manifest at
        -0.4 GPa; PWN: DFT relaxation at 0 GPa) and relax at each pressure of the grid in increasing order, each from the
        previous result after a random displacement of --kick A (fixed seed), so that the centric form can distort when
        it becomes unstable (mechanical limit, as the DFT compression scan).
  down  decompression of the collapsed form: start from the DFT collapsed structure (RHO: 2.0 GPa of the DFT compression
        scan; PWN: DFT relaxation at 1.9 GPa) and do the same in decreasing order.
Starting structures: dataset_analysis/rho_pwn_starts.extxyz. Relaxation: FrechetCellFilter with the scalar pressure,
first stage to 0.005 eV/A, then RFO (maxstep 0.04 A) to 0.001 eV/A, at most --maxsteps steps each. First stage:
--opt fire (default, as relax_compendium.py; output in dataset_analysis/rho_pwn) or --opt bfgs (BFGS, maxstep 0.04 A;
output in dataset_analysis/rho_pwn_bfgs). Both paths are sequential: each pressure starts from the structure relaxed at
the previous one.
Models as mmm_bench.py (sio2 = MACE-SiO2 epoch 41 target head, dp = DeePMD Si-ZEO22, mp0 = MACE-MP-0 medium,
matpes = MACE-MATPES-r2SCAN-0), float64.

Output (restartable: completed pressures are skipped and each path continues from its last structure):
  dataset_analysis/rho_pwn/<model>.jsonl          one line per (fw, path, P): E, V, H per atom, ring distortion, symmetry
  dataset_analysis/rho_pwn/<model>_<fw>_<path>.extxyz   relaxed structures in the order computed
Ring distortion: dT, mean over the primitive 8-rings of (longest - shortest T-T diagonal); dO, the same for the O-O
diagonals (dO/2 is the Delta of the RHO-family work). Centric form: dT < 0.5 A.

Usage (rubia, in Pressure_multihead, conda env mace2; GPU):
  python dataset_analysis/rho_pwn_branches.py --model sio2          # then dp, mp0, matpes
  python dataset_analysis/rho_pwn_branches.py --model sio2 --fw RHO --dP 0.1
  python dataset_analysis/rho_pwn_branches.py --model sio2 --fw RHO --opt bfgs     # BFGS+RFO (11 Dec 2026)
  python dataset_analysis/rho_pwn_branches.py --model sio2 --fw RHO --opt bfgs --paths sym   # centric form, Im-3m imposed
Crossing of the enthalpies of both forms and figure: dataset_analysis/rho_crossing.py, make_fig5_rho_pwn.py.
"""
import argparse, json, os, sys, time, warnings
import numpy as np
from ase.io import read, write
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE, RFO, BFGS
from ase.units import GPa
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='sio2')
ap.add_argument('--path'); ap.add_argument('--head')
ap.add_argument('--mp0', default='medium')
ap.add_argument('--device', default='cuda')
ap.add_argument('--fw', default='RHO,PWN')
ap.add_argument('--dP', type=float, default=0.05)
ap.add_argument('--kick', type=float, default=0.01)
ap.add_argument('--maxsteps', type=int, default=3000)
ap.add_argument('--starts', default='dataset_analysis/rho_pwn_starts.extxyz')
ap.add_argument('--opt', choices=['fire', 'bfgs'], default='fire', help='first stage before RFO')
ap.add_argument('--paths', default='up,down',
                help='up, down and/or sym (sym: compression of the centric form with its Im-3m symmetry imposed, FixSymmetry,\n'
                     'no random displacement; gives the enthalpy of the centric form also beyond its mechanical limit, as the\n'
                     'symmetric DFT relaxations)')
ap.add_argument('--out', help='default: dataset_analysis/rho_pwn (fire) or dataset_analysis/rho_pwn_bfgs (bfgs)')
a = ap.parse_args()
if a.out is None:
    a.out = 'dataset_analysis/rho_pwn' + ('' if a.opt == 'fire' else '_bfgs')
GRID = {'RHO': (-0.4, 2.0), 'PWN': (0.0, 2.0)}
EV_A3 = 160.21766


# ---------------------------------------------------------------- 8-ring distortion (as g12_structure.py)
def si_graph(at):
    Z = at.get_atomic_numbers(); si = np.where(Z == 14)[0]; ox = np.where(Z == 8)[0]
    cell = at.cell.array; inv = np.linalg.inv(cell); pos = at.positions
    edges = {i: [] for i in si}
    for o in ox:
        d = pos[si] - pos[o]; f = d @ inv; s = -np.round(f); d = (f + s) @ cell
        k = np.argsort(np.linalg.norm(d, axis=1))[:2]
        (p, sp), (q, sq) = (si[k[0]], s[k[0]]), (si[k[1]], s[k[1]])
        sh = (sq - sp).astype(int)
        edges[p].append((q, tuple(sh), o)); edges[q].append((p, tuple(-sh), o))
    return si, edges


def rings8(si, edges):
    seen, res = set(), []
    for s in si:
        stack = [(s, (0, 0, 0), [s], [(0, 0, 0)], [])]
        while stack:
            n, sh, path, shs, oxs = stack.pop()
            for (m, d, o) in edges[n]:
                ns = tuple(np.add(sh, d))
                if m == s and len(path) == 8 and ns == (0, 0, 0):
                    key = (tuple(sorted(path)), frozenset(zip(path, shs)))
                    if key not in seen:
                        seen.add(key); res.append((list(path), list(shs), oxs + [(o, sh)]))
                elif len(path) < 8 and m > s and m not in path:
                    stack.append((m, ns, path + [m], shs + [ns], oxs + [(o, sh)]))
    return res


def bfs(edges, p, sp, q, sq, maxd):
    front = {(p, sp)}; seen = set(front)
    for d in range(1, maxd + 1):
        nf = set()
        for (n, sh) in front:
            for (m, dd, o) in edges[n]:
                st = (m, tuple(np.add(sh, dd)))
                if st == (q, sq):
                    return d
                if st not in seen:
                    seen.add(st); nf.add(st)
        front = nf
    return maxd + 1


def primitive(edges, path, shs):
    for i in range(8):
        for k, lim in ((4, 3), (3, 2)):
            j = (i + k) % 8
            if bfs(edges, path[i], shs[i], path[j], shs[j], lim) <= lim:
                return False
    return True


def ring_distortion(at, rings, cell0):
    """Positions are followed continuously from the starting structure (no wrapping), so the ring images stay valid;
    the image shifts are applied with the current cell."""
    cell = at.cell.array; inv = np.linalg.inv(cell); pos = at.positions; dT, dO = [], []
    for path, shs, oxs in rings:
        T = np.array([pos[p] + np.array(s) @ cell for p, s in zip(path, shs)])
        O = []
        for k in range(8):
            mid = 0.5 * (T[k] + T[(k + 1) % 8]); f = (pos[oxs[k][0]] - mid) @ inv
            O.append(mid + (f - np.round(f)) @ cell)
        O = np.array(O)
        t = [np.linalg.norm(T[k] - T[k + 4]) for k in range(4)]; q = [np.linalg.norm(O[k] - O[k + 4]) for k in range(4)]
        dT.append(max(t) - min(t)); dO.append(max(q) - min(q))
    return float(np.mean(dT)), float(np.mean(dO))


def spacegroup(at, prec):
    try:
        import spglib
        return spglib.get_spacegroup((at.cell.array, at.get_scaled_positions(), at.get_atomic_numbers()), symprec=prec)
    except Exception:
        return '?'


# ---------------------------------------------------------------- calculator
if a.model == 'lj':                 # only to test the bookkeeping of this script
    from ase.calculators.lj import LennardJones
    calc = LennardJones(sigma=2.6, epsilon=0.01, rc=6.0)
else:
    from mmm_bench import calculator
    calc = calculator(a)

os.makedirs(a.out, exist_ok=True)
jf = f'{a.out}/{a.model}.jsonl'
done = set()
if os.path.exists(jf):
    for line in open(jf):
        r = json.loads(line); done.add((r['fw'], r['path'], round(r['P'], 3)))
starts = {(s.info['fw'], s.info['path']): s for s in read(a.starts, index=':')}

for fw in a.fw.split(','):
    lo, hi = GRID[fw]
    grid = np.round(np.arange(lo, hi + 1e-9, a.dP), 3)
    for path in a.paths.split(','):
        P_list = grid[::-1] if path == 'down' else grid
        s0 = starts[(fw, 'down' if path == 'down' else 'up')]
        si, edges = si_graph(s0)
        rings = [r for r in rings8(si, edges) if primitive(edges, r[0], r[1])]
        sf = f'{a.out}/{a.model}_{fw}_{path}.extxyz'
        at = read(sf, index=-1) if os.path.exists(sf) else s0.copy()
        print(f'{a.model} {fw} {path}: {len(rings)} primitive 8-rings, {len(P_list)} pressures', flush=True)
        for P in P_list:
            if (fw, path, round(float(P), 3)) in done:
                continue
            at = at.copy()
            if path == 'sym':
                from ase.constraints import FixSymmetry
                from ase.spacegroup.symmetrize import refine_symmetry
                refine_symmetry(at, symprec=0.1, verbose=False)     # the DFT start is Im-3m only to 0.05 A
                at.set_constraint(FixSymmetry(at, symprec=0.01))
            else:
                at.rattle(stdev=a.kick, seed=int(round(1000 * P)) + 10000 + (0 if path == "up" else 7))
            at.calc = calc
            t0 = time.time()
            flt = FrechetCellFilter(at, scalar_pressure=float(P) * GPa)
            o1 = FIRE(flt, logfile=None) if a.opt == 'fire' else BFGS(flt, maxstep=0.04, logfile=None)
            o1.run(fmax=0.005, steps=a.maxsteps)
            o2 = RFO(flt, maxstep=0.04, logfile=None); conv = o2.run(fmax=0.001, steps=a.maxsteps)
            n = len(at); E = at.get_potential_energy(); V = at.get_volume()
            dT, dO = ring_distortion(at, rings, s0.cell.array)
            rec = dict(model=a.model, opt=a.opt, fw=fw, path=path, P=float(P), natoms=n, E=E / n, V=V, H=(E + P * V / EV_A3) / n,
                       a=[float(x) for x in at.cell.cellpar()[:3]], dT=dT, dO=dO,
                       sg01=spacegroup(at, 0.01), sg1=spacegroup(at, 0.1),
                       Fmax=float(np.linalg.norm(at.get_forces(), axis=1).max()),
                       P_an=float(-at.get_stress()[:3].mean() * EV_A3), conv=bool(conv),
                       nsteps=o1.nsteps + o2.nsteps, time_s=round(time.time() - t0, 1))
            with open(jf, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            out = at.copy(); out.set_constraint(); out.info = dict(model=a.model, fw=fw, path=path, P=float(P))
            write(sf, out, format='extxyz', append=True)
            print(f'  {fw} {path:4s} {P:+.2f} GPa  V/V0start {V / s0.get_volume():.3f}  dT {dT:.2f}  {rec["sg1"]:14s} '
                  f'{o1.nsteps}+{o2.nsteps} steps  conv {conv}  {rec["time_s"]} s', flush=True)
