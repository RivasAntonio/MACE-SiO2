#!/usr/bin/env python3
"""
Geometric analysis of pore-window and framework ring distortions in AFI zeolite.

Builds the Si-Si graph through bridging oxygens using ASE (or fallback parsers),
enumerates minimal rings of specified lengths (default: 4MR, 6MR, 12MR for AFI),
and computes the trans-annular (opposite-oxygen) elliptic distortions:

    Individual ring distortions (δ_n):
      δ_4  = (1/2) |d_02 - d_13|                                    (4MR)
      δ_6  = (1/2) (max(d) - min(d)) across 3 opposite-O pairs      (6MR)
      δ_8  = (1/2) max(|d_04 - d_26|, |d_15 - d_37|)                (8MR)
      δ_12 = (1/2) (max(d) - min(d)) across 6 opposite-O diameters  (12MR channel)

    Aggregate mean ring distortions per structure (Δ_n):
      Δ_4  = mean(δ_4)
      Δ_6  = mean(δ_6)
      Δ_8  = mean(δ_8)
      Δ_12 = mean(δ_12) for 12MR main channel pore windows

Supports single files (.cif, .xyz, .traj, .data) or directories of multiple
pressure-optimized structures, with optional TSV export and pressure vs. Δ_n plotting.
"""

import os
import sys
import re
import glob
import argparse
from collections import defaultdict, deque
import numpy as np

try:
    import ase.io
    from ase.geometry import find_mic
    from ase.neighborlist import NeighborList
    HAS_ASE = True
except ImportError:
    HAS_ASE = False


# -----------------------------------------------------------------------
# 1. Structure parsing and distance calculation
# -----------------------------------------------------------------------
def pbc_dist(r1, r2, cell):
    """Compute periodic minimum image distance between two Cartesian points."""
    if HAS_ASE and isinstance(cell, np.ndarray) and cell.shape == (3, 3):
        diff_mic, d = find_mic(r1 - r2, cell)
        return float(d)
    else:
        # Fallback for orthogonal box vector [a, b, c]
        box = np.diag(cell) if isinstance(cell, np.ndarray) and cell.ndim == 2 else np.asarray(cell)
        d = r1 - r2
        d -= box * np.round(d / box)
        return float(np.linalg.norm(d))


def load_structure(fname):
    """Load structure from CIF, XYZ, Traj, or LAMMPS data file."""
    if HAS_ASE:
        try:
            atoms = ase.io.read(fname)
            si_indices = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == 'Si']
            o_indices = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == 'O']
            pos_si = atoms.positions[si_indices]
            pos_o = atoms.positions[o_indices]
            cell = np.array(atoms.get_cell())
            return pos_si, pos_o, cell, atoms
        except Exception:
            pass

    # Fallback parsers if ASE fails or is absent
    if fname.endswith('.data'):
        return parse_lammps_data(fname)
    else:
        return parse_cif_fallback(fname)


def parse_lammps_data(fname):
    """Fallback parser for LAMMPS data file (atom_style full)."""
    atoms = []
    box = [None] * 3
    section = None
    with open(fname) as f:
        for line in f:
            ls = line.strip()
            if 'xlo xhi' in line:
                p = line.split()
                box[0] = float(p[1]) - float(p[0])
                continue
            if 'ylo yhi' in line:
                p = line.split()
                box[1] = float(p[1]) - float(p[0])
                continue
            if 'zlo zhi' in line:
                p = line.split()
                box[2] = float(p[1]) - float(p[0])
                continue
            if ls.startswith('Atoms'):
                section = 'Atoms'
                continue
            if ls.startswith(('Bonds', 'Velocities', 'Angles', 'Masses',
                              'Bond Coeffs', 'Angle Coeffs', 'Pair Coeffs')):
                section = ls.split()[0]
                continue
            if section == 'Atoms':
                p = ls.split()
                if len(p) >= 7:
                    try:
                        aid = int(p[0])
                        atype = int(p[2])
                        x, y, z = float(p[4]), float(p[5]), float(p[6])
                        atoms.append((aid, atype, x, y, z))
                    except (ValueError, IndexError):
                        continue
    pos_si = np.array([[a[2], a[3], a[4]] for a in atoms if a[1] == 1])
    pos_o = np.array([[a[2], a[3], a[4]] for a in atoms if a[1] == 2])
    return pos_si, pos_o, np.diag(box), None


def parse_cif_fallback(fname):
    """Fallback CIF parser for orthogonal/cubic cells."""
    cell = {}
    atoms = []
    in_loop = False
    cols = []
    with open(fname) as f:
        for line in f:
            ls = line.strip()
            if ls.startswith('_cell_length_a '): cell['a'] = float(ls.split()[1])
            elif ls.startswith('_cell_length_b '): cell['b'] = float(ls.split()[1])
            elif ls.startswith('_cell_length_c '): cell['c'] = float(ls.split()[1])
            elif ls == 'loop_':
                in_loop = True
                cols = []
            elif in_loop and ls.startswith('_'):
                cols.append(ls)
            elif in_loop and ls and not ls.startswith('_'):
                if 'atom_site' not in (cols[0] if cols else ''):
                    in_loop = False
                    cols = []
                    continue
                p = ls.split()
                try:
                    ix = next(i for i, c in enumerate(cols) if c.endswith('fract_x'))
                    iy = next(i for i, c in enumerate(cols) if c.endswith('fract_y'))
                    iz = next(i for i, c in enumerate(cols) if c.endswith('fract_z'))
                    il = next(i for i, c in enumerate(cols)
                              if c.endswith('type_symbol') or c.endswith('label'))
                except StopIteration:
                    in_loop = False
                    cols = []
                    continue
                if len(p) > max(ix, iy, iz, il):
                    sym = p[il].rstrip('0123456789')
                    atoms.append((sym, float(p[ix]), float(p[iy]), float(p[iz])))
    a = cell.get('a', 1.0)
    b = cell.get('b', a)
    c = cell.get('c', a)
    box = np.diag([a, b, c])
    si_frac = [(t[1], t[2], t[3]) for t in atoms if t[0].lower().startswith('si')]
    o_frac = [(t[1], t[2], t[3]) for t in atoms if t[0].lower().startswith('o')]
    pos_si = np.array(si_frac) * np.array([a, b, c])
    pos_o = np.array(o_frac) * np.array([a, b, c])
    return pos_si, pos_o, box, None


# -----------------------------------------------------------------------
# 2. Build Si-O bonds and Si-Si graph
# -----------------------------------------------------------------------
def build_graph(pos_si, pos_o, cell, atoms_obj=None, cutoff=1.95):
    """
    Build Si-Si neighbor graph connected via bridging oxygens.
    Returns:
      adj[i] = set of Si neighbors of Si i
      bridge[(i, j)] = O index bridging Si i and Si j (i < j)
    """
    if HAS_ASE and atoms_obj is not None:
        nl = NeighborList([cutoff / 2.0] * len(atoms_obj), self_interaction=False, bothways=True)
        nl.update(atoms_obj)
        si_indices = [i for i, sym in enumerate(atoms_obj.get_chemical_symbols()) if sym == 'Si']
        o_indices = [i for i, sym in enumerate(atoms_obj.get_chemical_symbols()) if sym == 'O']
        atom_to_si = {orig: i for i, orig in enumerate(si_indices)}
        atom_to_o = {orig: i for i, orig in enumerate(o_indices)}

        si_o = defaultdict(list)
        for si_local, si_orig in enumerate(si_indices):
            indices, offsets = nl.get_neighbors(si_orig)
            for neighbor in indices:
                if neighbor in atom_to_o:
                    si_o[si_local].append(atom_to_o[neighbor])
    else:
        si_o = defaultdict(list)
        for i, rs in enumerate(pos_si):
            for k, ro in enumerate(pos_o):
                if pbc_dist(rs, ro, cell) < cutoff:
                    si_o[i].append(k)

    o_to_si = defaultdict(list)
    for i, oo in si_o.items():
        for k in oo:
            o_to_si[k].append(i)

    adj = defaultdict(set)
    bridge = {}
    for k, sl in o_to_si.items():
        if len(sl) == 2:
            a, b = sl
            adj[a].add(b)
            adj[b].add(a)
            bridge[(min(a, b), max(a, b))] = k

    return adj, bridge


# -----------------------------------------------------------------------
# 3. Ring enumeration (minimal, no chord / SSSR)
# -----------------------------------------------------------------------
def bfs_distances(adj, n_nodes):
    """Compute shortest-path distances between all node pairs."""
    INF = 10**9
    D = np.full((n_nodes, n_nodes), INF, dtype=np.int32)
    for start in range(n_nodes):
        D[start, start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if D[start, v] == INF:
                    D[start, v] = D[start, u] + 1
                    q.append(v)
    return D


def is_sssr_minimal(cycle, dist):
    """Strict SSSR criterion: for every pair (c_i, c_j), graph dist >= cycle dist."""
    n = len(cycle)
    for i in range(n):
        for j in range(i + 1, n):
            cd = min(j - i, n - (j - i))
            if dist[cycle[i], cycle[j]] < cd:
                return False
    return True


def find_rings_of_length(adj, L, dist):
    """Pruned DFS ring enumeration finding minimal rings of exact length L."""
    seen = set()
    rings = []
    for u in sorted(adj):
        stack = [(u, (u,))]
        while stack:
            node, path = stack.pop()
            if len(path) == L:
                if u in adj[node]:
                    fs = frozenset(path)
                    if fs not in seen:
                        seen.add(fs)
                        if is_sssr_minimal(path, dist):
                            rings.append(path)
                continue
            rem = L - len(path)
            for nbr in adj[node]:
                if nbr not in path and dist[nbr, u] <= rem:
                    stack.append((nbr, path + (nbr,)))
    return rings


def unwrap_cycle_coords(cycle, pos, cell):
    """Unwrap cycle vertex coordinates using minimum image convention."""
    coords = [pos[cycle[0]].copy()]
    for i in range(1, len(cycle)):
        prev = coords[-1]
        curr = pos[cycle[i]].copy()
        if HAS_ASE and isinstance(cell, np.ndarray) and cell.shape == (3, 3):
            diff_mic, d = find_mic(curr - prev, cell)
            coords.append(prev + diff_mic)
        else:
            box = np.diag(cell) if isinstance(cell, np.ndarray) and cell.ndim == 2 else np.asarray(cell)
            diff = curr - prev
            diff -= box * np.round(diff / box)
            coords.append(prev + diff)
    return np.array(coords)


def is_channel_12ring(cycle, pos_si, cell, radius_tol=0.20):
    """Check if 12MR forms a regular open pore channel window (low radial dispersion)."""
    coords = unwrap_cycle_coords(cycle, pos_si, cell)
    centroid = coords.mean(axis=0)
    rs = np.linalg.norm(coords - centroid, axis=1)
    if rs.mean() < 1e-6:
        return False
    return (rs.std() / rs.mean()) < radius_tol


# -----------------------------------------------------------------------
# 4. Distortion metrics
# -----------------------------------------------------------------------
def ring_bridging_oxygens(cycle, bridge):
    """Extract ordered bridging oxygen indices for a ring cycle."""
    n = len(cycle)
    o = []
    for k in range(n):
        a, b = cycle[k], cycle[(k + 1) % n]
        key = (min(a, b), max(a, b))
        if key not in bridge:
            return None
        o.append(bridge[key])
    return o


def distortion_4MR(cycle, bridge, pos_o, cell):
    """4MR distortion: δ_4 = (1/2)|d_02 - d_13|."""
    o = ring_bridging_oxygens(cycle, bridge)
    if o is None:
        return None
    d02 = pbc_dist(pos_o[o[0]], pos_o[o[2]], cell)
    d13 = pbc_dist(pos_o[o[1]], pos_o[o[3]], cell)
    return 0.5 * abs(d02 - d13)


def distortion_6MR(cycle, bridge, pos_o, cell):
    """6MR distortion: δ_6 = (1/2)(max(d) - min(d)) across the 3 opposite-O pairs."""
    o = ring_bridging_oxygens(cycle, bridge)
    if o is None:
        return None
    d = [pbc_dist(pos_o[o[k]], pos_o[o[(k + 3) % 6]], cell) for k in range(3)]
    return 0.5 * (max(d) - min(d))


def distortion_8MR(cycle, bridge, pos_o, cell):
    """8MR distortion: δ_8 = (1/2) max(|d_04 - d_26|, |d_15 - d_37|)."""
    o = ring_bridging_oxygens(cycle, bridge)
    if o is None:
        return None
    d = [pbc_dist(pos_o[o[k]], pos_o[o[(k + 4) % 8]], cell) for k in range(4)]
    return 0.5 * max(abs(d[0] - d[2]), abs(d[1] - d[3]))


def distortion_12MR(cycle, bridge, pos_o, cell):
    """
    12MR channel distortion:
      δ_12 = (1/2)(max(d) - min(d)) across the 6 opposite-O diameters.
    Returns:
      delta, d_min, d_max, d_mean, aspect_ratio (d_max / d_min)
    """
    o = ring_bridging_oxygens(cycle, bridge)
    if o is None:
        return None
    d = [pbc_dist(pos_o[o[k]], pos_o[o[(k + 6) % 12]], cell) for k in range(6)]
    d_min = min(d)
    d_max = max(d)
    d_mean = float(np.mean(d))
    delta = 0.5 * (d_max - d_min)
    aspect = (d_max / d_min) if d_min > 1e-6 else 1.0
    return delta, d_min, d_max, d_mean, aspect


# -----------------------------------------------------------------------
# 5. Analysis workflows
# -----------------------------------------------------------------------
def analyse_structure(fname, lengths=(4, 6, 12), verbose=True):
    """Analyse rings and distortions for a single structure file."""
    pos_si, pos_o, cell, atoms = load_structure(fname)
    adj, bridge = build_graph(pos_si, pos_o, cell, atoms_obj=atoms)
    n_nodes = len(pos_si)
    dist = bfs_distances(adj, n_nodes)

    results = {}
    if verbose:
        print(f"\nStructure: {os.path.basename(fname)}")
        print(f"  Si atoms: {len(pos_si)}, O atoms: {len(pos_o)}")
        if HAS_ASE and atoms is not None:
            cellpar = atoms.get_cell().cellpar()
            print(f"  Cell: a={cellpar[0]:.3f} Å, b={cellpar[1]:.3f} Å, c={cellpar[2]:.3f} Å, "
                  f"α={cellpar[3]:.1f}°, β={cellpar[4]:.1f}°, γ={cellpar[5]:.1f}°")

    for L in lengths:
        rings = find_rings_of_length(adj, L, dist)
        if L == 4:
            d4 = [distortion_4MR(c, bridge, pos_o, cell) for c in rings]
            d4 = [v for v in d4 if v is not None]
            mean_d4 = float(np.mean(d4)) if d4 else 0.0
            results[4] = dict(n_rings=len(rings), deltas=np.array(d4), Delta=mean_d4)
            if verbose:
                print(f"  4MR (n={len(rings)}): Δ_4 = {mean_d4:.4f} Å "
                      f"(δ_4 max = {max(d4) if d4 else 0.0:.4f} Å, min = {min(d4) if d4 else 0.0:.4f} Å)")
        elif L == 6:
            d6 = [distortion_6MR(c, bridge, pos_o, cell) for c in rings]
            d6 = [v for v in d6 if v is not None]
            mean_d6 = float(np.mean(d6)) if d6 else 0.0
            results[6] = dict(n_rings=len(rings), deltas=np.array(d6), Delta=mean_d6)
            if verbose:
                print(f"  6MR (n={len(rings)}): Δ_6 = {mean_d6:.4f} Å "
                      f"(δ_6 max = {max(d6) if d6 else 0.0:.4f} Å, min = {min(d6) if d6 else 0.0:.4f} Å)")
        elif L == 8:
            d8 = [distortion_8MR(c, bridge, pos_o, cell) for c in rings]
            d8 = [v for v in d8 if v is not None]
            mean_d8 = float(np.mean(d8)) if d8 else 0.0
            results[8] = dict(n_rings=len(rings), deltas=np.array(d8), Delta=mean_d8)
            if verbose:
                print(f"  8MR (n={len(rings)}): Δ_8 = {mean_d8:.4f} Å "
                      f"(δ_8 max = {max(d8) if d8 else 0.0:.4f} Å, min = {min(d8) if d8 else 0.0:.4f} Å)")
        elif L == 12:
            # Separate channel 12MRs from corrugated wall 12MRs
            chan_rings = [c for c in rings if is_channel_12ring(c, pos_si, cell)]
            chan_metrics = [distortion_12MR(c, bridge, pos_o, cell) for c in chan_rings]
            chan_deltas = [m[0] for m in chan_metrics if m is not None]
            chan_dmin = [m[1] for m in chan_metrics if m is not None]
            chan_dmax = [m[2] for m in chan_metrics if m is not None]
            chan_aspect = [m[4] for m in chan_metrics if m is not None]

            all_metrics = [distortion_12MR(c, bridge, pos_o, cell) for c in rings]
            all_deltas = [m[0] for m in all_metrics if m is not None]

            mean_d12_chan = float(np.mean(chan_deltas)) if chan_deltas else 0.0
            mean_d12_all = float(np.mean(all_deltas)) if all_deltas else 0.0

            results[12] = dict(
                n_rings_total=len(rings),
                n_rings_channel=len(chan_rings),
                channel_deltas=np.array(chan_deltas),
                channel_dmin=np.array(chan_dmin),
                channel_dmax=np.array(chan_dmax),
                channel_aspect=np.array(chan_aspect),
                Delta_12_chan=mean_d12_chan,
                all_deltas=np.array(all_deltas),
                Delta_12_all=mean_d12_all
            )
            if verbose:
                print(f"  12MR main channel (n={len(chan_rings)}): "
                      f"Δ_12 = {mean_d12_chan:.4f} Å (max δ_12 = {max(chan_deltas) if chan_deltas else 0.0:.4f} Å) | "
                      f"diameters: min={np.mean(chan_dmin):.3f} Å, max={np.mean(chan_dmax):.3f} Å, "
                      f"aspect ratio = {np.mean(chan_aspect):.3f}")
                print(f"  12MR all minimal (n={len(rings)}): Δ_12_all = {mean_d12_all:.4f} Å")

    return results


def extract_pressure_from_filename(fname):
    """Extract pressure value in GPa from filename if present (e.g. optimized_1.4GPa.cif)."""
    m = re.search(r'([0-9\.]+)GPa', os.path.basename(fname))
    return float(m.group(1)) if m else None


def plot_distortions_vs_pressure(summary_rows, output_path="AFI_Delta_vs_Pressure.png"):
    """Generate publication-ready plot of pressure vs mean ring distortions (Δ_n)."""
    import matplotlib.pyplot as plt

    # Filter rows with numeric pressure
    valid_rows = [r for r in summary_rows if r.get('pressure_GPa') is not None]
    if not valid_rows:
        print("Warning: No numeric pressure values found in data for plotting.")
        return

    valid_rows.sort(key=lambda r: r['pressure_GPa'])
    pressures = [r['pressure_GPa'] for r in valid_rows]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    # Plot styling
    plt.rcParams.update({
        'axes.labelsize': 18,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 15,
        'font.family': 'sans-serif',
    })

    if 'Delta_4' in valid_rows[0]:
        d4_vals = [r['Delta_4'] for r in valid_rows]
        ax.plot(pressures, d4_vals, marker='s', markersize=8, linewidth=2.2,
                color='#1f77b4', label=r'$\Delta_4$ (4MR)')

    if 'Delta_6' in valid_rows[0]:
        d6_vals = [r['Delta_6'] for r in valid_rows]
        ax.plot(pressures, d6_vals, marker='^', markersize=8, linewidth=2.2,
                color='#2ca02c', label=r'$\Delta_6$ (6MR)')

    if 'Delta_12_chan' in valid_rows[0]:
        d12_vals = [r['Delta_12_chan'] for r in valid_rows]
        ax.plot(pressures, d12_vals, marker='o', markersize=8, linewidth=2.2,
                color='#d62728', label=r'$\Delta_{12}$ (12MR channel)')

    if 'Delta_8' in valid_rows[0]:
        d8_vals = [r['Delta_8'] for r in valid_rows]
        ax.plot(pressures, d8_vals, marker='D', markersize=8, linewidth=2.2,
                color='#9467bd', label=r'$\Delta_8$ (8MR)')

    ax.set_xlabel('Pressure (GPa)', fontsize=18)
    ax.set_ylabel(r'Mean Ring Distortion $\Delta_n$ ($\mathrm{\AA}$)', fontsize=18)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(frameon=True, framealpha=0.9, loc='upper left')

    # Formatting axes ticks
    ax.tick_params(axis='both', which='major', labelsize=15, length=6, width=1.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"\nSaved distortion vs pressure plot to: {output_path}")


# -----------------------------------------------------------------------
# 6. Command-line interface
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        'input',
        nargs='?',
        default='.',
        help='Input structure file (.cif, .xyz, .data), wildcard pattern, or directory'
    )
    parser.add_argument(
        '--lengths', '-L',
        default='4,6,12',
        help='Ring lengths to enumerate (default: 4,6,12 for AFI; use 4,6,8 for RHO)'
    )
    parser.add_argument(
        '--detail',
        action='store_true',
        help='Print individual ring distortion values (δ_n)'
    )
    parser.add_argument(
        '--output', '-o',
        default=None,
        help='Export pressure vs distortion summary to TSV file'
    )
    parser.add_argument(
        '--plot', '-p',
        nargs='?',
        const='AFI_Delta_vs_Pressure.png',
        default=None,
        help='Generate and save plot of Pressure vs Delta_n (default: AFI_Delta_vs_Pressure.png)'
    )

    args = parser.parse_args()
    lengths = tuple(int(x) for x in args.lengths.split(','))

    # Resolve input files
    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, 'optimized_*.cif')))
        if not files:
            files = sorted(glob.glob(os.path.join(args.input, '*.cif'))) + \
                    sorted(glob.glob(os.path.join(args.input, '*.xyz')))
    elif any(c in args.input for c in ['*', '?', '[']):
        files = sorted(glob.glob(args.input))
    else:
        files = [args.input]

    if not files:
        print(f"Error: No structure files found matching '{args.input}'")
        sys.exit(1)

    # Sort by pressure if pressure tags exist
    files.sort(key=lambda f: (extract_pressure_from_filename(f) is None, extract_pressure_from_filename(f) or 0.0))

    summary_rows = []

    print("=" * 88)
    print(f"AFI Ring Distortion Analysis ({len(files)} file(s)) | Rings: {lengths}")
    print("=" * 88)

    for f in files:
        res = analyse_structure(f, lengths=lengths, verbose=True)
        p_val = extract_pressure_from_filename(f)

        row = {'file': os.path.basename(f), 'pressure_GPa': p_val}
        for L in lengths:
            if L in [4, 6, 8] and L in res:
                row[f'Delta_{L}'] = float(res[L]['Delta'])
                row[f'delta_{L}_max'] = float(np.max(res[L]['deltas'])) if len(res[L]['deltas']) > 0 else np.nan
            elif L == 12 and 12 in res:
                row['Delta_12_chan'] = float(res[12]['Delta_12_chan'])
                row['delta_12_chan_max'] = float(np.max(res[12]['channel_deltas'])) if len(res[12]['channel_deltas']) > 0 else np.nan
                row['d_min_12_chan'] = float(np.mean(res[12]['channel_dmin'])) if len(res[12]['channel_dmin']) > 0 else np.nan
                row['d_max_12_chan'] = float(np.mean(res[12]['channel_dmax'])) if len(res[12]['channel_dmax']) > 0 else np.nan
                row['aspect_ratio_12'] = float(np.mean(res[12]['channel_aspect'])) if len(res[12]['channel_aspect']) > 0 else np.nan
                row['Delta_12_all'] = float(res[12]['Delta_12_all'])
        summary_rows.append(row)

        if args.detail:
            for L in lengths:
                if L in res:
                    print(f"\n  Per-ring δ_{L} values [Å]:")
                    arr = res[L]['channel_deltas'] if L == 12 else res[L]['deltas']
                    for idx, v in enumerate(arr):
                        print(f"    Ring #{idx + 1:02d}: δ_{L} = {v:.4f} Å")

    print("\n" + "=" * 88)
    print("Summary Table (Δ_n = mean δ_n per ring class):")
    print("=" * 88)
    header = f"{'Pressure (GPa)':>14} | {'Δ_4 (Å)':>10} | {'Δ_6 (Å)':>10} | {'Δ_12 chan (Å)':>14} | {'d_min (Å)':>10} | {'d_max (Å)':>10} | {'Aspect':>7}"
    print(header)
    print("-" * len(header))

    for r in summary_rows:
        p_str = f"{r['pressure_GPa']:14.2f}" if r['pressure_GPa'] is not None else f"{r['file']:>14}"
        d4_str = f"{r.get('Delta_4', float('nan')):10.4f}"
        d6_str = f"{r.get('Delta_6', float('nan')):10.4f}"
        d12_str = f"{r.get('Delta_12_chan', float('nan')):14.4f}"
        dmin_str = f"{r.get('d_min_12_chan', float('nan')):10.3f}"
        dmax_str = f"{r.get('d_max_12_chan', float('nan')):10.3f}"
        asp_str = f"{r.get('aspect_ratio_12', float('nan')):7.3f}"
        print(f"{p_str} | {d4_str} | {d6_str} | {d12_str} | {dmin_str} | {dmax_str} | {asp_str}")

    # Export TSV if requested
    if args.output:
        import csv
        keys = list(summary_rows[0].keys())
        with open(args.output, 'w', newline='') as f_out:
            writer = csv.DictWriter(f_out, fieldnames=keys, delimiter='\t')
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved summary table to: {args.output}")

    # Generate plot if requested
    if args.plot:
        plot_distortions_vs_pressure(summary_rows, output_path=args.plot)


if __name__ == '__main__':
    main()
