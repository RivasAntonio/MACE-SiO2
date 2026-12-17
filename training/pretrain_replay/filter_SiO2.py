#!/usr/bin/env python3
from ase.io import read, write

def filter_xyz(input_path, output_path, target_formula="SiO2"):
    frames = read(input_path, ":")
    keep = [
        atoms
        for atoms in frames
        if atoms.info.get("formula") == target_formula
    ]
    if keep:
        write(output_path, keep, format="extxyz")
    else:
        print(f"No se encontraron frames con formula={target_formula}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Filtra un EXTXYZ por formula=SiO2")
    parser.add_argument("input", help="Ruta al archivo EXTXYZ de entrada")
    parser.add_argument("output", help="Ruta del archivo EXTXYZ filtrado")
    parser.add_argument("--formula", default="SiO2", help="Valor del keyword formula a conservar")
    args = parser.parse_args()

    filter_xyz(args.input, args.output, args.formula)
