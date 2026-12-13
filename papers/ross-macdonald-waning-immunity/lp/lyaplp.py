import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sympy as sp, sys, itertools, time
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from box5 import phys
from scipy.optimize import linprog, differential_evolution
# state: S,I,R,Iv (vector total at its limit, Sv=Nv-Iv). normalised coordinates x_i = X_i/X_i*.
s_,i_,r_,v_=sp.symbols('s i r v',positive=True)
def build(e,o,d,sg, deg_cubic=False):
    P=phys(e,o,d,sg); Lh,bv,mu,r1,r2,Lv,bh,mv,de=P
    Ss,Is,Rs,Ivs=sg,1.0,(1-e-d)/(e+o),1.0; Nv=Lv/mv; Svs=Nv-Ivs
    S,I,R,Iv=s_*Ss,i_*Is,r_*Rs,v_*Ivs; Sv=Nv-Iv; N=S+I+R; Ns=Ss+Is+Rs
    f=[(Lh-bv*Iv*S-mu*S+r2*R)/Ss,(bv*Iv*S-(mu+de+r1)*I)/Is,(r1*I-(r2+mu)*R)/Rs,(bh*Sv*I-mv*Iv)/Ivs]  # d/dt of normalised vars
    X=[s_,i_,r_,v_]; n=N/Ns; sv=Sv/Svs
    W=lambda x: x-1-sp.log(x)
    basis={}
    for nm,x in [('s',s_),('i',i_),('r',r_),('v',v_),('n',n),('sv',sv)]:
        basis['W'+nm]=W(x)
        for a in (sp.Rational(1,2),2,3):
            basis[f'G{a}_{nm}']=(x**a-1)/a-sp.log(x)
    basis['Wq']=r_-1-sp.Rational(105,100)*sp.log((r_+sp.Rational(5,100))/sp.Rational(105,100))
    basis['Vc']=sg*W(s_)+W(i_)+(Svs/Ivs)*W(sv)*0+W(sv)*Svs*(bv*Ivs*Ss/(bh*Svs*Is))+W(v_)*Ivs*(bv*Ivs*Ss/(bh*Svs*Is))
    dev={'s':s_-1,'i':i_-1,'r':r_-1,'v':v_-1,'n':n-1}
    for (a,x),(b,y) in itertools.combinations_with_replacement(dev.items(),2): basis[f'Q{a}{b}']=x*y
    if deg_cubic:
        for c in itertools.combinations_with_replacement(dev.items(),3): basis['C'+''.join(k for k,_ in c)]=c[0][1]*c[1][1]*c[2][1]
    for a in ('s','r','n'):
        for b in ('s','r','n','i'):
            basis[f'R{a}{b}']=dev[a]*dev[b]/{'s':s_,'r':r_,'n':n,'i':i_}[b] if False else None
    basis={k:v for k,v in basis.items() if v is not None}
    import os
    sub=os.environ.get('SUBSET')
    if sub: basis={k:v for k,v in basis.items() if k in sub.split(',')}
    names=list(basis)
    ders=[sum(sp.diff(basis[k],x)*fx for x,fx in zip(X,f)) for k in names]
    fd=sp.lambdify((s_,i_,r_,v_),ders,'numpy')
    global LOGROWS
    LOGROWS=[np.array([1.0 if (k=='W'+x or k=='Vc' or (k.startswith('G') and k.endswith('_'+x))) else 0.0 for k in names]) for x in ('s','i','r','v','sv')]
    LOGROWS=[r for r in LOGROWS if r.sum()>0]
    meta=dict(Ss=Ss,Rs=Rs,Ns=Ns,Nmax=Lh/mu,Nv=Nv,Svs=Svs)
    return names,fd,meta
def sample(meta,K,rng,sc=1.2):
    Z=np.exp(rng.normal(0,sc,(4,K)))
    near=1+0.03*rng.normal(size=(4,K)); Z=np.where(rng.random(K)<0.25,np.abs(near),Z)
    N=Z[0]*meta['Ss']+Z[1]+Z[2]*meta['Rs']; ok=(N<=meta['Nmax'])&(Z[3]<meta['Nv']*0.9999)
    return Z[:,ok]
def evalD(fd,Z):
    D=np.array([np.broadcast_to(np.asarray(x,float),Z.shape[1]) for x in fd(*Z)])   # nb x K
    dist=((Z-1)**2).sum(0)
    return D,dist
LOGROWS=None
def solveLP(D,dist,kappa=0.02):
    nb,K=D.shape
    # c = cp - cm, sum(cp+cm) <= 1 ; maximise t s.t. D^T c + t*dist <= 0
    A=np.hstack([D.T,-D.T,dist[:,None]]); A=A/np.maximum(np.abs(A).max(1,keepdims=True),1e-300); b=np.zeros(K)
    A2=np.hstack([np.ones(2*nb),[0.0]])[None,:]
    A=np.vstack([A,A2]); b=np.r_[b,1.0]
    if LOGROWS is not None:
        for row in LOGROWS:
            A=np.vstack([A,np.r_[-row,row,0.0][None,:]]); b=np.r_[b,-kappa]
    cobj=np.zeros(2*nb+1); cobj[-1]=-1
    res=linprog(cobj,A_ub=A,b_ub=b,bounds=[(0,None)]*(2*nb)+[(None,None)],method='highs')
    if res.x is None: print('LP status',res.status,res.message); return np.r_[np.zeros(nb),-1.0]
    x=res.x; return np.r_[x[:nb]-x[nb:2*nb],x[-1]]
if __name__=='__main__':
    e,o,d,sg=[float(x) for x in sys.argv[1:5]]
    names,fd,meta=build(e,o,d,sg); rng=np.random.default_rng(0)
    Z=sample(meta,30000,rng); D,dist=evalD(fd,Z)
    for it in range(15):
        r=solveLP(D,dist)
        c=r[:-1]; t=r[-1]
        # adversarial check on fresh samples + local search
        Z2=sample(meta,200000,np.random.default_rng(it+1)); D2,d2=evalD(fd,Z2); v=(c@D2)/d2
        worst=np.argsort(-v)[:400]
        print(f'iter {it}: LP margin t={t:.3e}  fresh-sample max Vdot/dist={v.max():.3e}  basis={len(names)}',flush=True)
        if v.max()<=0 and t>0: break
        Z=np.concatenate([Z,Z2[:,worst]],1); D,dist=evalD(fd,Z)
    top=np.argsort(-np.abs(c))[:12]; print('largest coefficients:',[(names[k],round(c[k],4)) for k in top])
    np.save('coef.npy',c)
