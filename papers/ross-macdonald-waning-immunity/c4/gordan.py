import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os; os.environ['SUBSET']='Vc,Qnn,Qrr,Qrn,Wr'
sys.path.insert(0,_os.path.join(_ROOT,'lp')); sys.path.insert(0,_os.path.join(_ROOT,'c4'))
import numpy as np, sympy as sp, lyaplp
from scipy.optimize import linprog
from cert4d import terms, E_,O_,D_,G_,PR,QN, s,i,r,v,w
P=[float(x) for x in sys.argv[1:5]]; seed=int(sys.argv[5]) if len(sys.argv)>5 else 0
names,fd,meta=lyaplp.build(*P); rng=np.random.default_rng(seed)
ub=np.array([np.log(meta['Nmax']/meta['Ss']),np.log(meta['Nmax']),np.log(meta['Nmax']/meta['Rs']),np.log(meta['Nv'])])
L=10
Z=np.exp(-L+(ub[:,None]+L)*rng.random((4,300000))); h=rng.random(Z.shape[1])<0.3
Z[3,h]=meta['Nv']-np.exp(-L+(np.log(meta['Nv'])+L)*rng.random(h.sum()))
Z=np.concatenate([Z,np.abs(1+0.05*rng.normal(size=(4,10000))),np.abs(1+0.3*rng.normal(size=(4,30000)))],1)
feas=(Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']<meta['Nmax'])&(Z[3]<meta['Nv']*(1-1e-12))&(Z.min(0)>0)
Z=Z[:,feas]; D,dist=lyaplp.evalD(fd,Z); nb,K=D.shape
Dn=D/np.maximum(np.abs(D).max(0,keepdims=True),1e-300)
res=linprog(np.zeros(K),A_eq=np.vstack([Dn,np.ones((1,K))]),b_eq=np.r_[np.zeros(nb),1.0],bounds=[(0,None)]*K,method='highs')
print('feasible samples',K,' Gordan LP feasible:',res.status==0)
if res.status!=0: sys.exit()
y=res.x; sup=np.where(y>1e-12)[0]; pts=Z[:,sup].T
print('support states (s,i,r,v):'); print(np.array2string(pts,precision=6))
R=lambda x: sp.Rational(float(x))
e,o,d,g=[R(x) for x in P]; rho=(1-e-d)/(e+o); Ns=g+1+rho; Nmax=Ns+d/e
sub0={E_:e,O_:o,D_:d,G_:g,PR:rho,QN:Ns}
order=names
M=sp.zeros(len(order),len(sup)); feas_exact=[]
for col,z in enumerate(pts):
    zz={s:R(z[0]),i:R(z[1]),r:R(z[2]),v:R(z[3]),w:2-R(z[3])}
    feas_exact.append(bool(zz[v]<2 and g*zz[s]+zz[i]+rho*zz[r]<=Nmax and min(zz[s],zz[i],zz[r],zz[v])>0))
    for row,nm in enumerate(order): M[row,col]=sp.nsimplify(terms[nm].subs(sub0).subs(zz))
print('all support states feasible (exact):',all(feas_exact))
print('exact rank:',M.rank(),' of',len(order))
ns=M.nullspace(); print('nullspace dim',len(ns))
ok=False
for vec in ns:
    sg=set(sp.sign(x) for x in vec)
    if len(sg)==1 and 0 not in sg: ok=True
print('EXACT GORDAN CERTIFICATE (no member of the family is a Lyapunov function):', ok and M.rank()==len(order) and all(feas_exact))
np.save('gordan_pts.npy',pts)
