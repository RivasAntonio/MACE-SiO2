#!/usr/bin/env python3
"""
compute_phonon_dos.py
---------------------
Reads phonopy YAML files (generated with MACE or any ASE-based calculator)
and computes:
  - Total phonon DOS  →  <name>_dos.dat
  - Partial (projected) phonon DOS  →  <name>_pdos.dat  (one column per species)

GPU is NOT required. All post-processing runs on CPU via phonopy.

Usage
-----
    python compute_phonon_dos.py                  # auto-discovers all YAMLs
    python compute_phonon_dos.py path/to/file.yaml  # single file
    python compute_phonon_dos.py --help

Dependencies
------------
    pip install phonopy numpy
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import phonopy
    from phonopy import Phonopy
    from phonopy.phonon.dos import TotalDos
    try:
        from phonopy.phonon.dos import PartialDos
    except ImportError:
        PartialDos = None  # newer phonopy removed this; PDOS accessed via ph API
except ImportError:
    sys.exit(
        "phonopy is not installed.\n"
        "Install it with:  pip install phonopy"
    )

# ── Default parameters (edit freely) ─────────────────────────────────────────
MESH          = [4, 4, 4]   # q-point mesh for DOS integration
SIGMA         = None           # Gaussian smearing (THz); None → tetrahedron method
FREQ_MIN      = None           # THz; None → auto
FREQ_MAX      = None           # THz; None → auto
FREQ_PITCH    = 0.01           # THz; frequency resolution of the DOS curve
WITH_PDOS     = True           # also write partial (projected) DOS
# ─────────────────────────────────────────────────────────────────────────────

# Known YAML patterns produced by phonopy + MACE workflows
YAML_PATTERNS = [
    "*phonopy*.yaml",
    "*phonopy*.yml",
    "phonopy_disp.yaml",
    "phonopy.yaml",
]


def discover_yamls(root: Path) -> list[Path]:
    """Recursively find all phonopy YAML files under *root*."""
    found = []
    for pattern in YAML_PATTERNS:
        found.extend(root.rglob(pattern))
    # deduplicate while preserving order
    seen = set()
    unique = []
    for p in found:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return sorted(unique)


def load_phonopy(yaml_path: Path) -> Phonopy:
    """Load a Phonopy object from a phonopy YAML file."""
    ph = phonopy.load(str(yaml_path))
    if ph.force_constants is None:
        sys.exit(
            f"No force constants found in {yaml_path}.\n"
            "Make sure the YAML was produced after force-constant calculation."
        )
    return ph


def compute_dos(ph: Phonopy, yaml_path: Path):
    """Run mesh sampling and write DOS / PDOS .dat files."""
    out_dir  = yaml_path.parent
    stem     = yaml_path.stem          # e.g. ITW_pressure_0d00_phonopy_1x1x1

    # ── Mesh sampling ─────────────────────────────────────────────────────────
    print(f"  → Running mesh {MESH} …", end=" ", flush=True)
    ph.run_mesh(
        MESH,
        with_eigenvectors=WITH_PDOS,  # eigenvectors needed for PDOS
        is_mesh_symmetry=False,
    )
    print("done.")

    # ── Total DOS ─────────────────────────────────────────────────────────────
    ph.run_total_dos(
        sigma=SIGMA,
        freq_min=FREQ_MIN,
        freq_max=FREQ_MAX,
        freq_pitch=FREQ_PITCH,
        use_tetrahedron_method=(SIGMA is None),
    )
    tdos: TotalDos = ph.get_total_dos_dict()
    # keys: 'frequency_points', 'total_dos'
    freqs  = tdos["frequency_points"]   # shape (N,)
    dos    = tdos["total_dos"]           # shape (N,)

    dos_path = out_dir / f"{stem}_dos.dat"
    header   = (
        "Phonon Total DOS\n"
        f"Source : {yaml_path.name}\n"
        "Frequency(THz)   DOS(1/THz)"
    )
    np.savetxt(dos_path, np.column_stack([freqs, dos]),
               fmt="%14.6f  %14.6f", header=header)
    print(f"  ✓ Total DOS  →  {dos_path.relative_to(Path.cwd())}")

    # ── Partial (projected) DOS ───────────────────────────────────────────────
    if WITH_PDOS:
        # NOTE: tetrahedron method for PDOS allocates O(N_q * N_bands * N_freq * N_atoms)
        # which is several TiB for large unit cells. Always use Gaussian smearing here.
        pdos_sigma = SIGMA if SIGMA is not None else 0.1  # THz fallback
        ph.run_projected_dos(
            sigma=pdos_sigma,
            freq_min=FREQ_MIN,
            freq_max=FREQ_MAX,
            freq_pitch=FREQ_PITCH,
            use_tetrahedron_method=False,
        )
        pdos_dict = ph.get_projected_dos_dict()
        # projected_dos shape: (n_atoms, N_freq) — sum manually by species
        # IMPORTANT: use frequency points from the PDOS dict, not from total DOS
        # (they can differ in size when sigma differs from tetrahedron method)
        pdos_freqs = np.array(pdos_dict["frequency_points"])
        pdos_per_atom = np.array(pdos_dict["projected_dos"])

        symbols = ph.unitcell.symbols
        species = sorted(set(symbols))
        pdos_by_species = np.array([
            pdos_per_atom[[i for i, s in enumerate(symbols) if s == sp]].sum(axis=0)
            for sp in species
        ])  # shape: (n_species, N_freq)

        pdos_path = out_dir / f"{stem}_pdos.dat"
        col_labels = "  ".join(f"{sp:>14s}" for sp in species)
        header_p   = (
            "Phonon Partial (Projected) DOS — summed by species\n"
            f"Source : {yaml_path.name}\n"
            f"{'Frequency(THz)':>14s}  {col_labels}"
        )
        data_cols = [pdos_freqs] + [pdos_by_species[i] for i in range(len(species))]
        np.savetxt(pdos_path, np.column_stack(data_cols),
                   fmt="%14.6f  " + "  ".join(["%14.6f"] * len(species)),
                   header=header_p)
        print(f"  ✓ Partial DOS →  {pdos_path.relative_to(Path.cwd())}")


def process(yaml_path: Path):
    # Check if the calculation has already been done
    out_dir = yaml_path.parent
    stem = yaml_path.stem
    dos_path = out_dir / f"{stem}_dos.dat"
    pdos_path = out_dir / f"{stem}_pdos.dat"
    
    if WITH_PDOS:
        already_done = dos_path.exists() and pdos_path.exists()
    else:
        already_done = dos_path.exists()

    if already_done:
        print(f"\n{'─'*60}")
        print(f"Skipping: {yaml_path} (Outputs already exist)")
        return

    print(f"\n{'─'*60}")
    print(f"Processing: {yaml_path}")
    ph = load_phonopy(yaml_path)
    nat = len(ph.unitcell)
    print(f"  Unitcell: {nat} atoms  |  "
          f"Supercell: {ph.supercell_matrix.diagonal().tolist()}")
    compute_dos(ph, yaml_path)


def main():
    # Must declare globals BEFORE any reference to these names in this scope
    global MESH, SIGMA, FREQ_PITCH, WITH_PDOS

    parser = argparse.ArgumentParser(
        description="Compute phonon DOS .dat files from phonopy YAML outputs."
    )
    parser.add_argument(
        "yamls",
        nargs="*",
        help="Explicit YAML file paths. If omitted, all phonopy YAMLs under "
             "the current directory are processed automatically.",
    )
    parser.add_argument(
        "--mesh", nargs=3, type=int, default=MESH, metavar=("N1", "N2", "N3"),
        help=f"q-point mesh (default: {MESH})",
    )
    parser.add_argument(
        "--sigma", type=float, default=None,
        help="Gaussian smearing in THz. Default: tetrahedron method.",
    )
    parser.add_argument(
        "--freq-pitch", type=float, default=FREQ_PITCH,
        help=f"Frequency resolution in THz (default: {FREQ_PITCH})",
    )
    parser.add_argument(
        "--no-pdos", action="store_true",
        help="Skip partial (projected) DOS calculation.",
    )
    args = parser.parse_args()

    # Override module-level defaults with CLI args
    MESH       = args.mesh
    SIGMA      = args.sigma
    FREQ_PITCH = args.freq_pitch
    WITH_PDOS  = not args.no_pdos

    if args.yamls:
        yaml_paths = [Path(p) for p in args.yamls]
    else:
        print("Auto-discovering phonopy YAML files …")
        yaml_paths = discover_yamls(Path.cwd())
        if not yaml_paths:
            sys.exit("No phonopy YAML files found. Pass paths explicitly.")
        print(f"Found {len(yaml_paths)} file(s).")

    for yp in yaml_paths:
        process(yp)

    print(f"\n{'─'*60}")
    print(f"All done. Processed {len(yaml_paths)} file(s).")


if __name__ == "__main__":
    main()

