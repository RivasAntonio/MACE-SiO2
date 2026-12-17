#!/usr/bin/env python3
"""Run all standalone plotting scripts in Drive-MACE-SiO2/scripts/plotting/."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PLOTTING_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = PLOTTING_DIR.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from drive_paths import DATA_DIR, FIGURES_DIR


OPTIONAL_RAW_OR_VMD = {"plot_structure_snapshots.py", "render_vmd_polyhedra.py"}


def discover_scripts(include_optional: bool = False):
    return sorted(
        p for p in PLOTTING_DIR.glob("*.py")
        if p.name != Path(__file__).name
        and not p.name.startswith("_")
        and (include_optional or p.name not in OPTIONAL_RAW_OR_VMD)
    )


def main():
    parser = argparse.ArgumentParser(description="Run all plotting scripts.")
    parser.add_argument("--only", nargs="+", help="Run only scripts matching these substrings.")
    parser.add_argument("--include-optional", action="store_true", help="Also run optional VMD/raw snapshot scripts.")
    parser.add_argument("--list", action="store_true", help="List available plotting scripts and exit.")
    args = parser.parse_args()

    scripts = discover_scripts(include_optional=bool(args.only or args.include_optional))
    if args.only:
        scripts = [s for s in scripts if any(k in s.name for k in args.only)]

    if args.list:
        for s in scripts:
            print(s.name)
        return

    print(f"DATA_DIR:    {DATA_DIR}")
    print(f"FIGURES_DIR: {FIGURES_DIR}")
    print(f"Running {len(scripts)} plotting script(s)...\n")

    failed = []
    t0_all = time.time()
    for idx, script in enumerate(scripts, 1):
        t0 = time.time()
        res = subprocess.run([sys.executable, str(script)], env=os.environ.copy())
        dt = time.time() - t0
        status = "OK" if res.returncode == 0 else f"FAIL (rc={res.returncode})"
        print(f"[{idx}/{len(scripts)}] {script.name}: {status} ({dt:.1f}s)\n")
        if res.returncode != 0:
            failed.append(script.name)

    print(f"Completed {len(scripts)} script(s) in {time.time() - t0_all:.1f}s; failed: {len(failed)}")
    if failed:
        print("Failed scripts:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
