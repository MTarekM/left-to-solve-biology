import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'lp'))
from lyaplp import build, evalD
from scipy.optimize import differential_evolution
e,o,d,sg=[float(x) for x in sys.argv[1:5]]; c=np.load(sys.argv[5]); LO=float(sys.argv[6])
names,fd,meta=build(e,o,d,sg)
def vd(z):
    Z=np.exp(np.asarray(z,float))[:,None]
    N=Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']
    if N[0]>meta['Nmax'] or Z[3,0]>=meta['Nv']*0.99999: return -1e9
    D,dist=evalD(fd,Z); return (c@D)[0]/dist[0]
worst=-1e9
UB=[(LO,np.log(meta['Nmax']/meta['Ss'])),(LO,np.log(meta['Nmax'])),(LO,np.log(meta['Nmax']/meta['Rs'])),(LO,np.log(meta['Nv']))]
for sd in range(12):
    r=differential_evolution(lambda z:-vd(z),UB,seed=sd,maxiter=300,popsize=30,tol=1e-14,polish=True)
    worst=max(worst,-r.fun); print('seed',sd,'max Vdot/dist',-r.fun,'at',np.round(np.exp(r.x),5),flush=True)
# Hessian of Vdot at E*: should be negative definite
h=1e-4; H=np.zeros((4,4))
def V(x): Z=np.array(x)[:,None]; D,_=evalD(fd,Z); return (c@D)[0]
for i in range(4):
    for j in range(4):
        def at(a,b): x=np.ones(4); x[i]+=a; x[j]+=b; return V(x)
        H[i,j]=(at(h,h)-at(h,-h)-at(-h,h)+at(-h,-h))/(4*h*h)
print('eigs of Hessian of Vdot at E*:',np.linalg.eigvalsh((H+H.T)/2))
