#!/usr/bin/env python3
"""
Pore Volume and Accessible Surface Area (ASA) Calculation for Zeolite Frameworks

Calculates geometric pore volume, void fraction, and Accessible Surface Area (ASA)
for pure silica zeolite frameworks and dense silica polymorphs using:
  1. 3D Monte Carlo probe insertion for Accessible Pore Volume and Void Fraction (Helium probe, r = 1.20 Å)
  2. Shrake-Rupley sphere tessellation with Fibonacci golden-spiral point distribution for ASA (Nitrogen probe, r = 1.82 Å)

Output table:
  training/dft_dataset/zeolite_pore_volume_surface_area.tsv
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import ase.io
from scipy.spatial import cKDTree

# Physical constants
N_A = 6.02214076e23   # Avogadro's number (mol^-1)
SI_MASS = 28.0855     # Molar mass of Silicon (g/mol)
O_MASS = 15.9994      # Molar mass of Oxygen (g/mol)

# Van der Waals / Ionic radii (standard IZA / Zeo++ convention)
R_SI = 1.50           # Å
R_O = 1.35            # Å

# Standard probe kinetic radii
R_PROBE_HE = 1.20     # Å (Helium / Accessible Pore Volume probe)
R_PROBE_N2 = 1.82     # Å (Nitrogen / Kinetic Surface Area probe)


def calc_pore_volume_and_surface_area(atoms, n_samples=250000, n_surface_points=250):
    """
    Computes:
      - Crystal Density (g/cm³)
      - Accessible Void Fraction (%)
      - Accessible Pore Volume (cm³/g)
      - Accessible Surface Area (ASA in m²/g)
    """
    cell = np.array(atoms.get_cell())
    vol_A3 = atoms.get_volume()
    syms = atoms.get_chemical_symbols()
    
    n_si = sum(1 for s in syms if s != "O")
    n_o = sum(1 for s in syms if s == "O")
    molar_mass_g_mol = n_si * SI_MASS + n_o * O_MASS
    mass_g = molar_mass_g_mol / N_A
    density_g_cm3 = mass_g / (vol_A3 * 1e-24)
    
    radii = np.array([R_O if s == "O" else R_SI for s in syms])
    pos = atoms.positions
    
    # Fractional coordinates & 3x3x3 replication for periodic boundary conditions
    inv_cell = np.linalg.inv(cell)
    pos_frac = pos @ inv_cell
    shifts = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)])
    
    all_frac = (pos_frac[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    all_cart = all_frac @ cell
    all_radii = np.tile(radii, 27)
    
    kdtree = cKDTree(all_cart)
    
    # -------------------------------------------------------------------------
    # 1. Accessible Pore Volume (Monte Carlo probe insertion with He probe)
    # -------------------------------------------------------------------------
    np.random.seed(42)
    pts_frac = np.random.uniform(0, 1, (n_samples, 3))
    pts_cart = pts_frac @ cell
    
    dists, idxs = kdtree.query(pts_cart)
    atom_r = all_radii[idxs]
    
    # Point is accessible if distance to nearest atom center > (atom_radius + probe_radius)
    accessible_he = (dists > (atom_r + R_PROBE_HE))
    void_fraction_he = float(np.mean(accessible_he))
    pore_vol_cm3_g = (void_fraction_he * vol_A3 * 1e-24) / mass_g
    
    # -------------------------------------------------------------------------
    # 2. Accessible Surface Area (ASA in m²/g with N2 probe via Shrake-Rupley)
    # -------------------------------------------------------------------------
    indices = np.arange(0, n_surface_points, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / n_surface_points)
    theta = np.pi * (1 + 5**0.5) * indices
    sphere_pts = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)
    
    total_asa_A2 = 0.0
    for i, p0 in enumerate(pos):
        r_eff = radii[i] + R_PROBE_N2
        test_pts = p0 + sphere_pts * r_eff
        
        d_surf, _ = kdtree.query(test_pts, k=2)
        # Point is accessible if not overlapping with any neighbor atom
        is_accessible = (d_surf[:, 1] >= (R_O + R_PROBE_N2 - 0.05))
        total_asa_A2 += 4.0 * np.pi * (r_eff**2) * float(np.mean(is_accessible))
        
    asa_m2_g = (total_asa_A2 * 1e-20) / mass_g
    
    return {
        "Density_g_cm3": density_g_cm3,
        "Void_Fraction_pct": void_fraction_he * 100.0,
        "Pore_Volume_cm3_g": pore_vol_cm3_g,
        "ASA_N2_m2_g": asa_m2_g
    }


def main():
    base_dir = Path(__file__).resolve().parent
    categories = ["dense_phases", "small-medium-pore", "large-extra-large-pore"]
    
    results = []
    print("=" * 95)
    print("ZEOLITE FRAMEWORK PORE VOLUME AND ACCESSIBLE SURFACE AREA (ASA)")
    print("=" * 95)
    print(f"{'Category':<22} | {'Framework':<10} | {'Density (g/cm³)':<16} | {'Pore Vol (cm³/g)':<18} | {'ASA (m²/g)':<12} | {'Void (%)':<8}")
    print("-" * 95)
    
    for cat in categories:
        cat_dir = base_dir / cat
        if not cat_dir.exists():
            continue
        zeo_dirs = sorted([d for d in cat_dir.iterdir() if d.is_dir()])
        for zdir in zeo_dirs:
            zname = zdir.name
            xyz_file = zdir / f"{zname}.xyz"
            if not xyz_file.exists():
                continue
            atoms = ase.io.read(str(xyz_file), index=0)
            
            props = calc_pore_volume_and_surface_area(atoms)
            results.append({
                "Category": cat,
                "Framework": zname,
                **props
            })
            print(f"{cat:<22} | {zname:<10} | {props['Density_g_cm3']:12.2f}    | {props['Pore_Volume_cm3_g']:14.3f}    | {props['ASA_N2_m2_g']:9.1f}   | {props['Void_Fraction_pct']:6.1f}%")
            
    df = pd.DataFrame(results)
    out_tsv = base_dir / "zeolite_pore_volume_surface_area.tsv"
    df.to_csv(out_tsv, sep="\t", index=False)
    print("=" * 95)
    print(f"Results successfully saved to {out_tsv}")


if __name__ == "__main__":
    main()
