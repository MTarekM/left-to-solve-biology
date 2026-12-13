import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys, time
sys.path.insert(0,_os.path.join(_ROOT,'lp'))
import lyaplp
from lyaplp import build, evalD, sample
solveLP=lambda D,d: lyaplp.solveLP(D,d)
from scipy.optimize import differential_evolution
def run(e,o,d,sg,iters=40,lo=-9,verbose=True,cubic=False):
    names,fd,meta=build(e,o,d,sg,deg_cubic=cubic); rng=np.random.default_rng(0)
    Z=sample(meta,20000,rng); 
    # boundary-heavy samples
    ubs=np.array([np.log(meta['Nmax']/meta['Ss']),np.log(meta['Nmax']),np.log(meta['Nmax']/meta['Rs']),np.log(meta['Nv'])])[:,None]
    B=np.exp(-20+(ubs+20)*rng.random((4,60000)))
    half=rng.random(60000)<0.5; B[3,half]=meta['Nv']-np.exp(-20+(np.log(meta['Nv'])+20)*rng.random(half.sum())); N=B[0]*meta['Ss']+B[1]+B[2]*meta['Rs']; B=B[:,(N<=meta['Nmax'])&(B[3]<meta['Nv']*0.9999)]
    Z=np.concatenate([Z,B],1); D,dist=evalD(fd,Z)
    UB=[(-20,np.log(meta['Nmax']/meta['Ss'])),(-20,np.log(meta['Nmax'])),(-20,np.log(meta['Nmax']/meta['Rs'])),(-20,np.log(meta['Nv']))]
    for it in range(iters):
        r=solveLP(D,dist); c,t=r[:-1],r[-1]
        def vd(z):
            Zz=np.exp(np.asarray(z,float))[:,None]; N=Zz[0]*meta['Ss']+Zz[1]+Zz[2]*meta['Rs']
            if N[0]>meta['Nmax'] or Zz[3,0]>=meta['Nv']*0.99999: return -1e9
            Dd,dd=evalD(fd,Zz); return (c@Dd)[0]/dd[0]
        advs=[differential_evolution(lambda z:-vd(z),UB,seed=100*it+k,maxiter=150,popsize=25,tol=1e-12,polish=True) for k in range(3)]
        rg=np.random.default_rng(1000+it); G=np.exp(-12+(ubs+12)*rg.random((4,2000000))); hf=rg.random(2000000)<0.5; G[3,hf]=meta['Nv']*(1-1e-12)-np.exp(-20+(np.log(meta['Nv'])+20)*rg.random(hf.sum())); Ng=G[0]*meta['Ss']+G[1]+G[2]*meta['Rs']; G=G[:,(Ng<=meta['Nmax'])&(G[3]<meta['Nv']*0.9999)]
        Dg,dg=evalD(fd,G); vg=(c@Dg)/dg; jg=np.argsort(-vg)[:300]
        worst=max(max(-a.fun for a in advs),vg.max())
        if verbose: print(f'it {it}: t={t:.3e} adversary max Vdot/dist={worst:.3e}',flush=True)
        if worst<0 and t>0: return True,c,names
        cloud=np.concatenate([a.x[:,None]+0.3*np.random.default_rng(it).normal(size=(4,300)) for a in advs if -a.fun>=0]+[a.x[:,None] for a in advs]+[np.log(G[:,jg])],1)
        Zc=np.exp(cloud); N=Zc[0]*meta['Ss']+Zc[1]+Zc[2]*meta['Rs']; Zc=Zc[:,(N<=meta['Nmax'])&(Zc[3]<meta['Nv']*0.9999)]
        D2,d2=evalD(fd,Zc); D=np.concatenate([D,D2],1); dist=np.concatenate([dist,d2])
    return False,c,names
if __name__=='__main__':
    e,o,d,sg=[float(x) for x in sys.argv[1:5]]
    ok,c,names=run(e,o,d,sg,cubic=len(sys.argv)>5)
    print('SUCCESS' if ok else 'no success'); top=np.argsort(-np.abs(c))[:14]; print([(names[k],round(c[k],4)) for k in top])
    np.save('coef_cut.npy',c)
