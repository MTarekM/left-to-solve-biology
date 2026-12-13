"""oracle3 + corner (persistence) constraints: B_lim(s,r) <= -K*t on a grid."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np, time, sympy as sp
os.environ['SUBSET']=os.environ.get('FAMILY','Vc,Qnn,Qrr,Qrn,Wq')
sys.path.insert(0,_os.path.join(_ROOT,'lp')); sys.path.insert(0,_os.path.join(_ROOT,'c4'))
import vregion, lyaplp
from lyaplp import build, evalD
from cert4d import certify, terms, E_,O_,D_,G_,PR,QN, s,i,r,v,w,q, ETAQ
from scipy.optimize import linprog
tag=sys.argv[1]; P=[float(x) for x in sys.argv[2:6]]; Ls=[float(x) for x in sys.argv[6].split(',')]; budget=float(sys.argv[7]); KC=float(os.environ.get('KC','20'))
names,fd,meta=build(*P); rng=np.random.default_rng(0); t0=time.time()
e,o,d,g=P; rho=(1-e-d)/(e+o); Ns=g+1+rho; sub={E_:e,O_:o,D_:d,G_:g,PR:rho,QN:Ns}
# corner-limit features
sg=np.concatenate([np.geomspace(1e-3,1,300),np.linspace(1,(Ns+d/e)/g,300)]); rg=np.concatenate([[0],np.geomspace(1e-4,(Ns+d/e)/rho,120)])
SS,RR=np.meshgrid(sg,rg); SS=SS.ravel(); RR=RR.ravel(); ok=g*SS+rho*RR<=Ns+d/e; SS,RR=SS[ok],RR[ok]
feat=[]
for nm in names:
    if nm=='Vc':
        br=1+e*g*(SS-1)**2-o*rho*(SS-1)*(RR-1); feat.append(3-br/SS-2*np.sqrt(2*SS))
    else:
        ex=terms[nm].subs(sub).subs({i:0,v:0,w:2,q:r+ETAQ}); feat.append(sp.lambdify((s,r),ex,'numpy')(SS,RR)*np.ones_like(SS))
F=np.array(feat)   # nb x M
def solve(D,dist):
    nb,K=D.shape
    A=np.hstack([D.T,-D.T,dist[:,None]]); A=A/np.maximum(np.abs(A).max(1,keepdims=True),1e-300)
    Ac=np.hstack([F.T,-F.T,KC*np.ones((F.shape[1],1))]); Ac=Ac/np.maximum(np.abs(Ac[:,:-1]).max(1,keepdims=True),1e-300)
    A2=np.r_[np.ones(2*nb),0.0][None,:]
    rows=[A,Ac,A2]; b=[np.zeros(K),np.zeros(F.shape[1]),[1.0]]
    for row in (lyaplp.LOGROWS or []):
        rows.append(np.r_[-row,row,0.0][None,:]); b.append([-float(os.environ.get('KAPPA','1e-4'))])
    res=linprog(np.r_[np.zeros(2*nb),-1.0],A_ub=np.vstack(rows),b_ub=np.concatenate(b),bounds=[(0,None)]*(2*nb)+[(None,None)],method='highs')
    x=res.x; return np.r_[x[:nb]-x[nb:2*nb],x[-1]]
ub=np.array([np.log(meta['Nmax']/meta['Ss']),np.log(meta['Nmax']),np.log(meta['Nmax']/meta['Rs']),np.log(meta['Nv'])])
def rand(K,L):
    Z=np.exp(-L+(ub[:,None]+L)*rng.random((4,K))); h=rng.random(K)<0.3
    Z[3,h]=meta['Nv']-np.exp(-L+(np.log(meta['Nv'])+L)*rng.random(h.sum()))
    ok=(Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']<meta['Nmax'])&(Z[3]<meta['Nv']*(1-1e-12)); return Z[:,ok]
fn=f'D_{tag}.npy'
if os.path.exists(fn): D=np.load(fn); dist=np.load(f'dist_{tag}.npy')
else:
    Z=np.concatenate([rand(200000,Ls[-1]),np.abs(1+0.05*rng.normal(size=(4,5000))),np.abs(1+0.3*rng.normal(size=(4,20000)))],1)
    Z=Z[:,(Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']<meta['Nmax'])&(Z[3]<meta['Nv']*(1-1e-12))]; D,dist=evalD(fd,Z)
for L in Ls:
    k=0
    while time.time()-t0<budget:
        r_=solve(D,dist); c,t=r_[:-1],r_[-1]
        cl=(c@F).max()
        if t<=0: print(tag,'LP INFEASIBLE'); break
        res,B=certify(*P,c,names,Lcut=L,cap=60_000_000,verbose=False)
        if res=='CERTIFIED':
            print(f'{tag}: CERTIFIED on D_{L:g} after {k} rounds ({time.time()-t0:.0f}s); corner-limit max {cl:.3e}; coef',dict(zip(names,np.round(c,6))),flush=True)
            np.save(f'coef_{tag}_L{L:g}.npy',c); break
        if res!='FAILED': print(tag,'certifier',res,flush=True); break
        zc=np.exp((B[0::2]+B[1::2])/2)
        cloud=np.concatenate([zc[:,None],zc[:,None]*np.exp(rng.normal(0,0.01,(4,500))),zc[:,None]*np.exp(rng.normal(0,0.05,(4,500)))],1)
        ok=(cloud[0]*meta['Ss']+cloud[1]+cloud[2]*meta['Rs']<meta['Nmax'])&(cloud[3]<meta['Nv']*(1-1e-12)); cloud=cloud[:,ok]
        Dn,dn_=evalD(fd,cloud); D=np.concatenate([D,Dn],1); dist=np.concatenate([dist,dn_])
        print(f'  {tag} L{L:g} iter {k}: t={t:.2e} cornermax={cl:.2e} fail at {np.round(zc,5)} Vdot={c@Dn[:,0]:.2e} ({time.time()-t0:.0f}s)',flush=True); k+=1
np.save(fn,D); np.save(f'dist_{tag}.npy',dist)
