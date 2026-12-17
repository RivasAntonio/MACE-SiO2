"""Builds xml_parsed.pkl ({file name: vparse(file)}) for make_fig2.py.
make_fig2.py only uses the 0 GPa single point of tridymite (Set_05), so only that vasprun is parsed.
Usage: python build_xml_parsed.py <vasprun.xml> [<vasprun.xml> ...]"""
import sys, os, pickle
from vparse import vparse
res = {os.path.basename(f).replace('__vasprun.xml', ''): vparse(f) for f in sys.argv[1:]}
for k, v in res.items(): print(k, v['nSi'], round(v['V'], 3), v['E0'], v['complete'])
pickle.dump(res, open('xml_parsed.pkl', 'wb'))
