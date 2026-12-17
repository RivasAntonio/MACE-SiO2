# Análisis de las bases de datos (MACE-SiO2 frente a Si-ZEO22 y MatPES)

Scripts de la nota `methods_drafts/dataset_rationale.tex` (Figura `F_dataset_rationale.pdf`).
Las rutas de los datos brutos se toman de la variable `PM_ROOT` (por defecto `/mnt/user-data/uploads/Pressure_multihead`;
en rubia, `~/simul/mace/Pressure_multihead`). Datos brutos usados:
`Pressure_multihead/iza/*.cif`, `Pressure_multihead/splits/{val,test}.xyz`,
`Pressure_multihead/pretrain_replay/selected-zeolites*.xyz` y `Pressure_multihead/Si-ZEO22/data/*.npz`.

Orden:
1. `fetch.sh` + `parse_rm.py`: descarga las páginas de materiales de la IZA y clasifica cada topología
   (`iza_class.json`: pure_silica, alumino/borosilicate, germanosilicate, phosphate, other).
2. `read_iza.py`, `soap_iza.py`: CIF de la IZA (NJW se expande a mano) y SOAP promedio.
3. `read_ours.py`, `soap_cfg.py`: nuestras configuraciones (val+test) y MatPES SiO2.
4. `vsym.py`, `motifs_iza.py`, `motifs_ours.py`, `motif_stats2.py`: motivos de anillos (símbolo de circuitos más cortos).
5. `geom_compare.py`, `geom_stats.py`, `soap_div.py`: mismas 25 topologías, nosotros frente a Si-ZEO22.
6. `env_map.py`, `env_pca.py`: mapa de entornos locales (PCA del SOAP por Si) y cobertura cruzada.
7. `fw_cover.py`, `fw_cover2.py`: cobertura a nivel de framework (resultado: 27 al azar cubren igual o mejor).
8. `make_fig1.py --no-f`: figura (versión de cinco paneles del artículo).

Todo seguido: `bash run_fig1.sh`. Atajo sin datos brutos: `python make_fig1.py --no-f` con los intermedios incluidos.

SOAP: dscribe 2.1.2, r_cut 6 Å, n_max 8, l_max 6, sigma 0.5, centros Si, vectores normalizados.
