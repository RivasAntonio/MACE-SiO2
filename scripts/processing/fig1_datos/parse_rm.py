import re, html, glob, json, collections
res={}
for f in sorted(glob.glob('rm_*.html')):
    code=f[3:-5]
    t=open(f,encoding='latin-1').read()
    t=re.sub(r'<sub>\s*([^<]*)</sub>',r'\1',t)
    t=re.sub(r'<[^>]+>',' ',t); t=html.unescape(t); t=re.sub(r'\s+',' ',t)
    i=t.find('Materials *')
    body=t[i:] if i>=0 else t
    # framework compositions: [ ... ] - CODE
    comps=re.findall(r'\[\s*([^\[\]]{1,120}?)\s*\]\s*(?:[0-9/]+\s*)?-\s*'+re.escape(code.lstrip('-')),body)
    els=[]
    for c in comps:
        e=set(re.findall(r'([A-Z][a-z]?)',c))
        els.append(e)
    res[code]=dict(comps=comps,els=[sorted(e) for e in els])
json.dump(res,open('iza_comps.json','w'),indent=0)
def cls(code):
    E=[set(e) for e in res[code]['els']]
    if not E: return 'nodata'
    if any(e<= {'Si','O'} and 'Si' in e for e in E): return 'pure_silica'
    if any(e<= {'Si','O','Al','B'} and 'Si' in e for e in E): return 'alumino/borosilicate'
    if any('Ge' in e and 'P' not in e for e in E): return 'germanosilicate'
    if any('P' in e for e in E): return 'phosphate'
    return 'other'
c={k:cls(k) for k in res}
json.dump(c,open('iza_class.json','w'),indent=0)
print(collections.Counter(c.values()))
for k in ['AFI','MFI','HZF','ITT','UTL','RHO','CHA','OBW','WEI','GOO','PHI','THO','HEU','EAB','EZT','LAU','ITW','ITE','IWR','STT','AST','ISV','AFX','IFR','MOR','FER','LTA','FAU','MEL']:
    if k in c: print(k,c[k],res[k]['comps'][:3])
