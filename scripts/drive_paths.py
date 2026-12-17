"""Path helpers for repository processing and plotting scripts."""

import os
from pathlib import Path

DRIVE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = DRIVE_ROOT
RAW_DIR = Path(os.environ.get("MACE_RAW_DIR", os.environ.get("DRIVE_RAW_DIR", str(REPO_ROOT / "raw"))))
DATA_DIR = Path(os.environ.get("MACE_DATA_DIR", os.environ.get("DRIVE_DATA_DIR", str(REPO_ROOT / "data"))))
FIGURES_DIR = Path(os.environ.get("MACE_FIGURES_DIR", os.environ.get("DRIVE_FIGURES_DIR", str(REPO_ROOT / "figures"))))

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
