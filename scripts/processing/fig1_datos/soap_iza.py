import pickle, numpy as np, time
from dscribe.descriptors import SOAP
d=pickle.load(open('iza_atoms.pkl','rb'))
soap=SOAP(species=['O','Si'], r_cut=6.0, n_max=8, l_max=6, sigma=0.5, periodic=True, average='inner', sparse=False)
print('dim',soap.get_number_of_features())
X={}
t=time.time()
for c,a in d.items():
    si=[i for i,s in enumerate(a.get_chemical_symbols()) if s=='Si']
    X[c]=soap.create(a, centers=si)
print(time.time()-t)
pickle.dump(X,open('soap_iza.pkl','wb'))
