import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0,_os.path.join(_ROOT,'d4')); sys.path.insert(0,_os.path.join(_ROOT,'d4')); import numpy as np
from box5 import phys
from red4c import hmin
from scipy.optimize import minimize_scalar
def abc_of(A,e,d,o):
    mu=e; r1=1-e-d; r2=o
    return [A, A*d*(d+2*mu+r2)/r1**2, A*d/r1]
def best_A(e,o,d,s,N=400):
    par=phys(e,o,d,s); E=np.array([s,1.0,(1-e-d)/(e+o),1.0,1.0])
    grid=np.linspace(-6,6,49); v=[hmin(par,E,abc_of(10**x,e,d,o),N) for x in grid]; i=int(np.argmax(v))
    r=minimize_scalar(lambda x:-hmin(par,E,abc_of(10**x,e,d,o),N),bounds=(grid[max(i-1,0)],grid[min(i+1,48)]),method='bounded')
    return 10**r.x, -r.fun
if __name__=='__main__':
    rng=np.random.default_rng(int(sys.argv[1])); ok=0; K=int(sys.argv[2]); R=float(sys.argv[3]); rows=[]
    for k in range(K):
        e=rng.uniform(0.0,1); d=rng.uniform(0,1-e); o=np.exp(rng.uniform(-R,R)); s=np.exp(rng.uniform(-R,R))
        A,h=best_A(e,o,d,s); ok+=h>0; rows.append((e,o,d,s,A,h))
    print(f'diagonal family, ratios e^±{R}: ok {ok}/{K}')
    A=np.array(rows); bad=A[A[:,5]<=0]; np.set_printoptions(precision=4,suppress=True); print(bad[:8])
