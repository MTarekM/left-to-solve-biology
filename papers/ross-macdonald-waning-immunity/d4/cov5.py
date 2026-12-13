import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from red4c import hmin
from lyap4 import eq
from scipy.optimize import differential_evolution
for Rr,K,seed in [(2.3,40,11),(4.6,40,12)]:
    rng=np.random.default_rng(seed); ok=n=0; fails=[]
    for t in range(K):
        par=list(np.exp(rng.uniform(-Rr,Rr,9))); Lh,bv,mu,r1,r2,Lv,bh,mv,de=par
        R0=np.sqrt(bv*bh*Lh*Lv/(mu*mv**2*(mu+de+r1)))
        if R0<=1.05: par[1]*=4/R0**2
        try: E=eq(par)
        except Exception: continue
        n+=1
        f=lambda c: -hmin(par,E,[10**c[0],10**c[1],c[2]*10**c[1]],500)
        r=differential_evolution(f,[(-10,6),(-10,6),(-3,3)],seed=1,maxiter=150,popsize=15,tol=1e-12)
        h=hmin(par,E,[10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]],6000)
        if h>=0: ok+=1
        else: fails.append((round(de/mu,3),round(r1/(mu+r2),3),round(h,4)))
    print(f'ratios e^±{Rr}: condition holds at {ok}/{n} delta>0 parameter sets; fails (delta/mu, r1/(mu+r2), h): {fails[:8]}',flush=True)
