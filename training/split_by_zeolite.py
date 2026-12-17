#!/usr/bin/env python3
"""
Splits training/dft_dataset/all.xyz into three pore-size categories:
  1. dense_phases (non-porous silica polymorphs: COE, CRI, QUA, TRI)
  2. small-medium-pore (< 12 atoms pore window: 8MR and 10MR zeolites)
  3. large-extra-large-pore (>= 12 atoms pore window: 12MR, 16MR, 20MR zeolites)

Creates subdirectories for each individual framework within its category folder,
along with category-level combined .xyz datasets.
"""

import re
from pathlib import Path
from collections import Counter


CATEGORIES = {
    "dense_phases": [
        "COE", "CRI", "QUA", "TRI"
    ],
    "small-medium-pore": [
        "AFX", "AST", "CHA", "EAB", "FER", "GOO", "HEU", "ITE", "ITW",
        "LAU", "LTA", "MEL", "MFI", "OBW", "PHI", "RHO", "STT", "THO", "WEI"
    ],
    "large-extra-large-pore": [
        "AFI", "EZT", "FAU", "IFR", "ISV", "IWR", "MOR", "ZEO-5"
    ],
}

# Reverse lookup
ZEO_TO_CATEGORY = {}
for cat, zeos in CATEGORIES.items():
    for z in zeos:
        ZEO_TO_CATEGORY[z] = cat


def split_xyz_by_pore_size(input_xyz="all.xyz", output_base_dir="."):
    input_path = Path(input_xyz)
    output_dir = Path(output_base_dir)

    source_pattern = re.compile(r"source=(\S+)")
    sbu_pattern = re.compile(r"_SBU_([A-Za-z0-9\-]+?)_")

    zeolite_frames = Counter()
    category_frames = Counter()

    zeolite_files = {}
    category_files = {}

    # Open category-level files
    for cat in CATEGORIES:
        cat_dir = output_dir / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        category_files[cat] = open(cat_dir / f"{cat}.xyz", "w")

    print(f"Reading and partitioning {input_path} into pore-size categories...")

    total_frames = 0
    with open(input_path, "r") as f_in:
        while True:
            line_num = f_in.readline()
            if not line_num:
                break
            num_atoms = int(line_num.strip())
            comment_line = f_in.readline()

            m_src = source_pattern.search(comment_line)
            if not m_src:
                raise ValueError(f"Could not find source tag in line: {comment_line[:80]}")

            src = m_src.group(1)
            m_zeo = sbu_pattern.search(src)
            if not m_zeo:
                raise ValueError(f"Could not extract zeolite name from source: {src}")

            zeo_name = m_zeo.group(1).upper()
            atom_lines = [f_in.readline() for _ in range(num_atoms)]

            cat_name = ZEO_TO_CATEGORY.get(zeo_name)
            if not cat_name:
                raise ValueError(f"Unrecognized zeolite framework: {zeo_name}")

            # Ensure individual zeolite file handle
            if zeo_name not in zeolite_files:
                zeo_dir = output_dir / cat_name / zeo_name
                zeo_dir.mkdir(parents=True, exist_ok=True)
                zeolite_files[zeo_name] = open(zeo_dir / f"{zeo_name}.xyz", "w")

            frame_block = line_num + comment_line + "".join(atom_lines)

            # Write to individual framework file
            zeolite_files[zeo_name].write(frame_block)

            # Write to category-level combined file
            category_files[cat_name].write(frame_block)

            zeolite_frames[zeo_name] += 1
            category_frames[cat_name] += 1
            total_frames += 1

            if total_frames % 5000 == 0:
                print(f"  Processed {total_frames} frames...")

    # Close all files
    for f in zeolite_files.values():
        f.close()
    for f in category_files.values():
        f.close()

    print(f"\nDone! Processed {total_frames} frames across {len(CATEGORIES)} categories.\n")
    print(f"{'Category':<24} | {'Frameworks':<10} | {'Total Frames':<12} | {'Combined Size (MB)':<18}")
    print("-" * 72)

    for cat in CATEGORIES:
        cat_file = output_dir / cat / f"{cat}.xyz"
        size_mb = cat_file.stat().st_size / (1024 * 1024)
        print(f"{cat:<24} | {len(CATEGORIES[cat]):<10} | {category_frames[cat]:<12} | {size_mb:14.2f} MB")


if __name__ == "__main__":
    split_xyz_by_pore_size(
        input_xyz="/home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/training/dft_dataset/all.xyz",
        output_base_dir="/home/antonio/Documentos/papers/zeolite-mlff/Extra-Large-Pore/training/dft_dataset",
    )
