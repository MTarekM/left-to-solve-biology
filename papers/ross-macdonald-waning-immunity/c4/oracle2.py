import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np, time
os.environ['SUBSET']='Vc,Qnn,Qrr,Qrn,Wr'
sys.path.insert(0,_os.path.join(_ROOT,'lp')); sys.path.insert(0,_os.path.join(_ROOT,'c4'))
import vregion
import lyaplp
from lyaplp import build, evalD
from cert4d import certify
P=[float(x) for x in sys.argv[1:5]]; Lcut=float(sys.argv[5]); budget=float(sys.argv[6])
names,fd,meta=build(*P); rng=np.random.default_rng(1)
D=np.load('Dsamples.npy'); dist=np.load('dist.npy'); t0=time.time(); k=0
while time.time()-t0<budget:
    r=lyaplp.solveLP(D,dist); c,t=r[:-1],r[-1]
    if t<=0: print('LP INFEASIBLE: no member of the family has Vdot<0 on all sample states'); np.save('D_infeasible.npy',D); break
    res,B=certify(*P,c,names,Lcut=Lcut,cap=60_000_000,verbose=False)
    if res=='CERTIFIED': print('CERTIFIED with coef',dict(zip(names,c))); np.save('coef_certified.npy',c); break
    if res!='FAILED': print('certifier',res); np.save('coef_cand.npy',c); break
    zc=np.exp((B[0::2]+B[1::2])/2)
    cloud=np.concatenate([zc[:,None],zc[:,None]*np.exp(rng.normal(0,0.01,(4,500))),zc[:,None]*np.exp(rng.normal(0,0.05,(4,500)))],1)
    ok=(cloud[0]*meta['Ss']+cloud[1]+cloud[2]*meta['Rs']<=meta['Nmax'])&(cloud[3]<meta['Nv']); cloud=cloud[:,ok]
    Dn,dn_=evalD(fd,cloud); D=np.concatenate([D,Dn],1); dist=np.concatenate([dist,dn_])
    print(f'iter {k}: t={t:.3e} fail at {np.round(zc,4)} Vdot(c)={c@Dn[:,0]:.2e}  ({time.time()-t0:.0f}s)',flush=True); k+=1
np.save('Dsamples.npy',D); np.save('dist.npy',dist)
