import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, os
sys.path.insert(0,_os.path.join(_ROOT,'lp'))
from lyaplp import build, evalD
e,o,d,sg=[float(x) for x in sys.argv[1:5]]; c=np.load(sys.argv[5])
names,fd,meta=build(e,o,d,sg); rng=np.random.default_rng(int(sys.argv[6]) if len(sys.argv)>6 else 5); best=-np.inf
ub=[np.log(meta['Nmax']/meta['Ss']),np.log(meta['Nmax']),np.log(meta['Nmax']/meta['Rs'])]
for rep in range(8):
    K=1_000_000
    Z=np.exp(np.stack([rng.uniform(-10,ub[j],K) for j in range(3)]))
    v=np.where(rng.random(K)<0.5,np.exp(rng.uniform(-10,np.log(2),K)),meta['Nv']-np.exp(rng.uniform(-20,np.log(2),K)))
    Z=np.vstack([Z,v[None]]); ok=(Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']<=meta['Nmax'])&(Z[3]<meta['Nv']); Z=Z[:,ok]
    D,dist=evalD(fd,Z); val=c@D; j=val.argmax()
    if val[j]>best: best=val[j]; arg=Z[:,j]
print('dense check: max Vdot over ~8M feasible states =',best,'at',np.round(arg,5))
