"""8-rings of the RHO-family frameworks and their elliptic distortion (functions of rho_pwn_branches.py, plus Delta).

Delta, as in the RHO-family work and in Figure 5: for each primitive 8-ring, the four O-O diagonals O_k-O_(k+4)
form two perpendicular pairs, (0-4, 2-6) and (1-5, 3-7); the elliptic distortion of the ring is the larger of
|d(0-4) - d(2-6)|/2 and |d(1-5) - d(3-7)|/2. Delta is its mean over the primitive 8-rings of the cell. It is zero for
the centric form (Im-3m) by symmetry.
"""
import numpy as np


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




def ring_O(at, rings):
    """O positions of each ring in ring order (continuous images, current cell)."""
    cell = at.cell.array; inv = np.linalg.inv(cell); pos = at.positions; out = []
    for path, shs, oxs in rings:
        T = np.array([pos[p] + np.array(s) @ cell for p, s in zip(path, shs)])
        O = []
        for k in range(8):
            mid = 0.5 * (T[k] + T[(k + 1) % 8]); f = (pos[oxs[k][0]] - mid) @ inv
            O.append(mid + (f - np.round(f)) @ cell)
        out.append(np.array(O))
    return out


def delta(at, rings):
    vals = []
    for O in ring_O(at, rings):
        d = [np.linalg.norm(O[k] - O[k + 4]) for k in range(4)]
        vals.append(max(abs(d[0] - d[2]), abs(d[1] - d[3])) / 2)
    return float(np.mean(vals))


def rings_of(at):
    si, edges = si_graph(at)
    return [r for r in rings8(si, edges) if primitive(edges, r[0], r[1])]
