import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0,_os.path.join(_ROOT,'d4')); sys.path.insert(0,_os.path.join(_ROOT,'d4')); import numpy as np
from box5 import phys
from red4c import hmin
from diagfam import abc_of
def Astar(e,o,d,s): r1=1-e-d; return o*r1/(d*s*(2*e+o))
if __name__=='__main__':
    for R,lo in [(2.3,0),(4.6,0),(6.9,0)]:
        rng=np.random.default_rng(7); K=300; ok=0; bad=[]
        A=np.load('Arange.npy') if False else None
        for k in range(K):
            e=rng.uniform(0,1); d=rng.uniform(0,1-e); o=np.exp(rng.uniform(-R,R)); s=np.exp(rng.uniform(-R,R))
            par=phys(e,o,d,s); E=np.array([s,1.0,(1-e-d)/(e+o),1.0,1.0])
            h=hmin(par,E,abc_of(Astar(e,o,d,s),e,d,o),1500); ok+=h>0
            if h<=0: bad.append((e,o,d,s,h))
        print(f'A*=omega r1/(d sigma (2eps+omega)), ratios e^±{R}: ok {ok}/{K}'); np.set_printoptions(precision=4,suppress=True); print(np.array(bad[:6]))
