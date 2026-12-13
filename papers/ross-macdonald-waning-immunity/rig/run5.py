import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, time
sys.path.insert(0,_os.path.join(_ROOT,'rig')); sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from cert5 import certify
from red4c import hmin
from lyap4 import eq
from scipy.optimize import differential_evolution
Rr=float(sys.argv[1]); K=int(sys.argv[2]); seed=int(sys.argv[3])
rng=np.random.default_rng(seed); res=[]
for t in range(K):
    par=list(np.exp(rng.uniform(-Rr,Rr,9))); Lh,bv,mu,r1,r2,Lv,bh,mv,de=par
    R0=np.sqrt(bv*bh*Lh*Lv/(mu*mv**2*(mu+de+r1)))
    if R0<=1.05: par[1]*=4/R0**2
    if len(sys.argv)>4: par[8]=0.0
    E=eq(par)
    f=lambda c: -hmin(par,E,[10**c[0],10**c[1],c[2]*10**c[1]],500)
    r=differential_evolution(f,[(-10,6),(-10,6),(-3,3)],seed=1,maxiter=150,popsize=15,tol=1e-12)
    c=[10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]]; t0=time.time()
    out=certify(par,c)
    print(f'set {t}: grid h={-r.fun:.3g}  rigorous: {out[0]} ({out[1]} boxes, {time.time()-t0:.1f}s)',flush=True); res.append(out[0])
print('CERTIFIED',sum(x=='CERTIFIED' for x in res),'/',len(res))
