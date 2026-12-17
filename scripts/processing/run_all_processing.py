#!/usr/bin/env python3
"""Master orchestrator for Drive-MACE-SiO2/scripts/processing/ (raw/ -> data/)."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = PROC_DIR.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from drive_paths import DATA_DIR, RAW_DIR

ORDERED_SCRIPTS = [
    "process_t00_compendium.py",
    "process_t00_poreblazer.py",
    "process_t01_nte.py",
    "process_t03_phonons.py",
    "process_t04_bulk_modulus.py",
    "process_t05_rho.py",
    "process_t06_extra_large_pore.py",
    "process_t07_nve.py",
    "process_t08_t12_afi.py",
    "process_t09_ite.py",
    "process_t10_ju87.py",
    "process_t11_all_silica_fd.py",
    "process_t13_pwn.py",
    "process_shear_s21.py",
]


def main():
    parser = argparse.ArgumentParser(description="Run all Drive-MACE-SiO2 raw->data processing scripts.")
    parser.add_argument("--only", nargs="+", help="Run only scripts matching these substrings.")
    parser.add_argument("--skip", nargs="+", help="Skip scripts matching these substrings.")
    parser.add_argument("--list", action="store_true", help="List processing scripts in execution order.")
    args = parser.parse_args()

    scripts = [PROC_DIR / name for name in ORDERED_SCRIPTS if (PROC_DIR / name).exists()]
    if args.only:
        scripts = [s for s in scripts if any(k in s.name for k in args.only)]
    if args.skip:
        scripts = [s for s in scripts if not any(k in s.name for k in args.skip)]

    if args.list:
        for s in scripts:
            print(s.name)
        return

    print(f"RAW_DIR:  {RAW_DIR}")
    print(f"DATA_DIR: {DATA_DIR}")
    print(f"Running {len(scripts)} processing script(s)...\n")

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
