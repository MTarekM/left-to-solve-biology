"""Full pipeline at one parameter point: initial samples -> LP -> certify (DFS) -> feed failing point -> repeat."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np, time
os.environ['SUBSET']=os.environ.get('FAMILY','Vc,Qnn,Qrr,Qrn,Wr')
sys.path.insert(0,_os.path.join(_ROOT,'lp')); sys.path.insert(0,_os.path.join(_ROOT,'c4'))
import vregion, lyaplp
from lyaplp import build, evalD
from cert4d import certify
tag=sys.argv[1]; P=[float(x) for x in sys.argv[2:6]]; Ls=[float(x) for x in sys.argv[6].split(',')]; budget=float(sys.argv[7])
names,fd,meta=build(*P); rng=np.random.default_rng(0); t0=time.time()
ub=np.array([np.log(meta['Nmax']/meta['Ss']),np.log(meta['Nmax']),np.log(meta['Nmax']/meta['Rs']),np.log(meta['Nv'])])
def rand(K,L):
    Z=np.exp(-L+(ub[:,None]+L)*rng.random((4,K))); h=rng.random(K)<0.3
    Z[3,h]=meta['Nv']-np.exp(-L+(np.log(meta['Nv'])+L)*rng.random(h.sum()))
    ok=(Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']<=meta['Nmax'])&(Z[3]<meta['Nv']); return Z[:,ok]
fn=f'D_{tag}.npy'
if os.path.exists(fn): D=np.load(fn); dist=np.load(f'dist_{tag}.npy')
else:
    Z=np.concatenate([rand(200000,Ls[-1]),np.abs(1+0.05*rng.normal(size=(4,5000))),np.abs(1+0.3*rng.normal(size=(4,20000)))],1)
    Z=Z[:,(Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']<meta['Nmax'])&(Z[3]<meta['Nv']*(1-1e-12))]; D,dist=evalD(fd,Z)
for L in Ls:
    k=0
    while time.time()-t0<budget:
        r=lyaplp.solveLP(D,dist,kappa=float(os.environ.get('KAPPA','0.02'))); c,t=r[:-1],r[-1]
        if t<=0: print(tag,'L',L,'LP INFEASIBLE'); break
        res,B=certify(*P,c,names,Lcut=L,cap=60_000_000,verbose=False)
        if res=='CERTIFIED':
            print(f'{tag}: CERTIFIED on D_{L:g} after {k} rounds ({time.time()-t0:.0f}s) coef',dict(zip(names,np.round(c,6))),flush=True)
            np.save(f'coef_{tag}_L{L:g}.npy',c); break
        if res!='FAILED': print(tag,'certifier',res,flush=True); break
        zc=np.exp((B[0::2]+B[1::2])/2)
        cloud=np.concatenate([zc[:,None],zc[:,None]*np.exp(rng.normal(0,0.01,(4,500))),zc[:,None]*np.exp(rng.normal(0,0.05,(4,500)))],1)
        ok=(cloud[0]*meta['Ss']+cloud[1]+cloud[2]*meta['Rs']<meta['Nmax'])&(cloud[3]<meta['Nv']*(1-1e-12)); cloud=cloud[:,ok]
        Dn,dn_=evalD(fd,cloud); D=np.concatenate([D,Dn],1); dist=np.concatenate([dist,dn_])
        print(f'  {tag} L{L:g} iter {k}: t={t:.2e} fail at {np.round(zc,5)} Vdot={c@Dn[:,0]:.2e} ({time.time()-t0:.0f}s)',flush=True); k+=1
    else:
        print(tag,'budget exhausted at L',L); break
np.save(fn,D); np.save(f'dist_{tag}.npy',dist)
