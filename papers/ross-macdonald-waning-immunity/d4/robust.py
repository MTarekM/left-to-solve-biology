import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0,_os.path.join(_ROOT,'d4')); sys.path.insert(0,_os.path.join(_ROOT,'d4')); import numpy as np, itertools, time
from box5 import phys
from red4c import hmin
from scipy.optimize import differential_evolution
def robust_abc(box8,N=300):
    e0,e1,o0,o1,d0,d1,s0,s1=box8
    pts=[(e,np.exp(o),d,np.exp(s)) for e,o,d,s in itertools.product([e0,e1],[o0,o1],[d0,d1],[s0,s1])]+[((e0+e1)/2,np.exp((o0+o1)/2),(d0+d1)/2,np.exp((s0+s1)/2))]
    data=[(phys(*p),np.array([p[3],1.0,(1-p[0]-p[2])/(p[0]+p[1]),1.0,1.0])) for p in pts]
    f=lambda c: -min(hmin(par,E,[10**c[0],10**c[1],c[2]*10**c[1]],N) for par,E in data)
    r=differential_evolution(f,[(-6,6),(-6,6),(-3,3)],seed=1,maxiter=80,popsize=12,tol=1e-12)
    return [10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]],-r.fun
if __name__=='__main__':
    from mv5 import cert_box
    for w in [0.1,0.3]:
        box=[0.2*(1-w),0.2*(1+w),np.log(1-w),np.log(1+w),0.1*(1-w),0.1*(1+w),np.log(1-w),np.log(1+w)]
        t=time.time(); abc,h=robust_abc(box); print(w,'robust ABC',np.round(abc,4),'worst corner h',round(h,4),round(time.time()-t,1),flush=True)
        if h>0:
            t=time.time(); print('  ',cert_box(box,abc,cap=1_500_000),round(time.time()-t,1),flush=True)
