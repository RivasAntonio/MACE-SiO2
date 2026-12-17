"""Shared matplotlib styling and color/label definitions for Drive-MACE-SiO2."""

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import mace_sio2_style as st

COLORS = {
    "MACE-SiO2": st.MODELS["sio2"]["color"],
    "DeepMD": st.MODELS["dp"]["color"],
    "MACE-m0": st.MODELS["mp0"]["color"],
    "MACE-MP-0": st.MODELS["mp0"]["color"],
    "MACE-MatPES": st.MODELS["matpes"]["color"],
    "DFT": st.MODELS["dft"]["color"],
}

LABELS = {
    "MACE-SiO2": st.MODELS["sio2"]["label"],
    "DeepMD": st.MODELS["dp"]["label"],
    "MACE-m0": st.MODELS["mp0"]["label"],
    "MACE-MP-0": st.MODELS["mp0"]["label"],
    "MACE-MatPES": st.MODELS["matpes"]["label"],
    "DFT": st.MODELS["dft"]["label"],
}


def apply_custom_style():
    st.use()
