import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'lm'))
from lm import setup, samples, rows
from scipy.optimize import differential_evolution
rng=np.random.default_rng(3)
def opt(par,K=6000,it=150):
    P=setup(*par); I,R,Iv=samples(P,K,np.random.default_rng(1)); sc=P['m1']+P['m2']+P['mv']
    f=lambda y: np.max(rows(P,np.r_[y[0:3],1,0,-1,y[3:6],y[6:8]],I,R,Iv))/sc
    r=differential_evolution(f,[(-2,2)]*3+[(-3,3)]*3+[(-15,15)]*2,seed=1,maxiter=it,popsize=15,tol=1e-9)
    return r.fun, np.round(r.x,3)
for k in range(6):
    par=[np.exp(rng.uniform(-2.3,2.3)) for _ in range(8)]
    # ensure R0>1
    Lh,bv,mu,r1,r2,Lv,bh,mv=par; R0=np.sqrt(bv*bh*Lh*Lv/(mu*mv**2*(mu+r1)))
    if R0<=1: par[1]*=4/R0**2
    v,x=opt(par); print(np.round(par,3), 'measure',round(v,4), x, flush=True)
