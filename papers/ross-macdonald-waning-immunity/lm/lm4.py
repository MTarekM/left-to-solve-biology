import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'lm'))
from lm3 import measure, NORMS
from lm import setup
from scipy.optimize import differential_evolution
def compS(P,I,S,Iv):
    N,Nv,m1,m2,bv,bh,mv,r1=[P[k] for k in['N','Nv','m1','m2','bv','bh','mv','r1']]
    mu=m1-r1; r2=m2-mu; Sv=Nv-Iv; R=N-S-I
    d=np.stack([bv*S*Iv/I-m1, (mu*N+r2*R)/S-bv*Iv-mu, bh*Sv*I/Iv-mv]); L=np.log(np.stack([I,S,Iv]))
    a=np.zeros((3,3)+I.shape)
    a[0,0]=-m1; a[0,1]=bv*Iv; a[0,2]=bv*S; a[1,0]=-r2; a[1,1]=-bv*Iv-mu-r2; a[1,2]=-bv*S; a[2,0]=bh*Sv; a[2,2]=-bh*I-mv
    J=np.zeros_like(a)
    J[0,0]=a[0,0]+a[1,1]; J[0,1]=a[1,2]; J[0,2]=-a[0,2]
    J[1,0]=a[2,1]; J[1,1]=a[0,0]+a[2,2]; J[1,2]=a[0,1]
    J[2,0]=-a[2,0]; J[2,1]=a[1,0]; J[2,2]=a[1,1]+a[2,2]
    return J,d,L
def samp(P,K,rng):
    N,Nv=P['N'],P['Nv']; u=rng.dirichlet([1,1,1],K); I=N*u[:,0]; S=N*u[:,1]; Iv=Nv*rng.uniform(0,1,K)
    I=np.where(rng.random(K)<.5,I*10**rng.uniform(-3,0,K),I); S=np.where(rng.random(K)<.5,S*10**rng.uniform(-3,0,K),S)
    Iv=np.where(rng.random(K)<.5,Iv*10**rng.uniform(-3,0,K),Iv)
    return np.maximum(I,1e-9*N),np.maximum(S,1e-9*N),np.clip(Iv,1e-9*Nv,Nv*(1-1e-9))
if __name__=='__main__':
    par=[float(v) for v in sys.argv[1:9]]; P=setup(*par); I,S,Iv=samp(P,5000,np.random.default_rng(2))
    J,d,L=compS(P,I,S,Iv); sc=P['m1']+P['m2']+P['mv']
    for nm in NORMS:
        r=differential_evolution(lambda x: np.max(measure(J,d,L,x,nm))/sc,[(-2,2)]*9+[(-12,12)]*2,seed=1,maxiter=120,popsize=12,tol=1e-9)
        print(nm, round(r.fun,4), np.round(r.x,2), flush=True)
