import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0,_os.path.join(_ROOT,'rig')); sys.path.insert(0,_os.path.join(_ROOT,'d4')); sys.path.insert(0,_os.path.join(_ROOT,'alpha')); import numpy as np
from cert5 import certify; from red4c import hmin; from lyap4 import eq; from h3 import best
from scipy.optimize import differential_evolution
rng=np.random.default_rng(4); pts=[]
while len(pts)<20:
    E_=10**rng.uniform(-8,0);O=np.exp(rng.uniform(-4.6,4.6));S=np.exp(rng.uniform(-4.6,4.6));T=np.exp(rng.uniform(-4.6,4.6))
    rho=(1-E_)/(O+E_)
    if rho<1+S/(1+T) or best(E_,O,S)[0]>=0: continue
    pts.append((E_,O,S,T))
ok=0
for E_,O,S,T in pts:
    rho=(1-E_)/(O+E_); n=S+1+rho; par=[E_*n,1/S,E_,1-E_,O,1+T,1/T,1.0,0.0]
    Eq=eq(par)
    r=differential_evolution(lambda c:-hmin(par,Eq,[10**c[0],10**c[1],c[2]*10**c[1]],500),[(-10,6),(-10,6),(-3,3)],seed=1,maxiter=150,popsize=15,tol=1e-12)
    out=certify(par,[10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]],cap=3_000_000); ok+=out[0]=='CERTIFIED'
    print(f'{E_:.2e} {O:.3g} {S:.3g} {T:.3g}: {out[0]}',flush=True)
print('corner points rigorously certified:',ok,'/20')
