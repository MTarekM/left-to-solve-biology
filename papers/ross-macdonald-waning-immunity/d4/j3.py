import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from s4 import samp
from c4 import model
from scipy.optimize import differential_evolution
par=[float(v) for v in sys.argv[1:10]]; X=samp(par,4000,np.random.default_rng(1))
f,J=model(par,X); d=f/X; L=np.log(X); J3=J[:3,:3]; mu=par[2]
def m(y):
    al=y[:12].reshape(3,4); lk=np.r_[0,y[12:14]]; lp=lk[:,None]+al@L; R=[]
    for i in range(3):
        r=J3[i,i]+al[i]@d
        for j in range(3):
            if j!=i: r=r+np.abs(J3[i,j])*np.exp(lp[i]-lp[j])
        R.append(r)
    return np.max(R,0)
r=differential_evolution(lambda y: np.max(m(y)),[(-2,2)]*12+[(-10,10)]*2,seed=3,maxiter=300,popsize=15,tol=1e-10)
print('min over weights of sup mu(J3):',round(r.fun,4),' mu =',mu); print(np.round(r.x[:12].reshape(3,4),2),np.round(r.x[12:],2))
