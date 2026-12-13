import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'lm'))
from lm import setup, samples
from scipy.optimize import differential_evolution
def comp(P,I,R,Iv):
    N,Nv,m1,m2,bv,bh,mv,r1=[P[k] for k in['N','Nv','m1','m2','bv','bh','mv','r1']]
    S=N-I-R; Sv=Nv-Iv
    d=np.stack([bv*S*Iv/I-m1, r1*I/R-m2, bh*Sv*I/Iv-mv]); L=np.log(np.stack([I,R,Iv]))
    J=np.zeros((3,3)+I.shape)
    J[0,0]=-bv*Iv-m1-m2; J[0,2]=-bv*S; J[1,1]=-bv*Iv-m1-bh*I-mv; J[1,2]=-bv*Iv
    J[2,0]=-bh*Sv; J[2,1]=r1; J[2,2]=-m2-bh*I-mv
    return J,d,L
NORMS={'inf':None,'one':None,'m13_2':[[0,2],[1]],'m12_3':[[0,1],[2]],'m23_1':[[1,2],[0]]}
def measure(J,d,L,x,norm):
    al=np.zeros((3,3)); al[1]=x[0:3]; al[2]=x[3:6]; g=x[6:9]; lk=np.array([0,x[9],x[10]])
    lp=lk[:,None]+al@L
    B=np.empty_like(J)
    for i in range(3):
        for j in range(3): B[i,j]=J[i,j]*np.exp(lp[i]-lp[j])
        B[i,i]=J[i,i]+(al[i]-g)@d
    if norm=='inf': return np.max([B[i,i]+sum(abs(B[i,j]) for j in range(3) if j!=i) for i in range(3)],0)
    if norm=='one': return np.max([B[j,j]+sum(abs(B[i,j]) for i in range(3) if i!=j) for j in range(3)],0)
    # norm max(|z_a|+|z_b|, |z_c|): measure = max over the two groups (block formula, l1 inside group, columns of group)
    (a,b),(c,)=NORMS[norm]
    m1=np.maximum(B[a,a]+abs(B[b,a]),B[b,b]+abs(B[a,b]))+0  # mu_1 of 2x2 block
    m1=np.maximum(B[a,a]+abs(B[b,a])+abs(B[c,a]),B[b,b]+abs(B[a,b])+abs(B[c,b]))
    m2=B[c,c]+np.maximum(abs(B[a,c]),abs(B[b,c]))
    return np.maximum(m1,m2)
par=[float(v) for v in sys.argv[1:9]]; P=setup(*par); I,R,Iv=samples(P,5000,np.random.default_rng(2))
J,d,L=comp(P,I,R,Iv); sc=P['m1']+P['m2']+P['mv']
for nm in NORMS:
    r=differential_evolution(lambda x: np.max(measure(J,d,L,x,nm))/sc,[(-2,2)]*9+[(-12,12)]*2,seed=1,maxiter=120,popsize=12,tol=1e-9)
    print(nm, round(r.fun,4), np.round(r.x,2), flush=True)
