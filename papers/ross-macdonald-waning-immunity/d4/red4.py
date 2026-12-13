import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sympy as sp, sys
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from lyap4 import eq
W,Y,X,A,B,C,mu,de,r1,r2=sp.symbols('W Y X A B C mu de r1 r2',real=True)
m2=mu+r2; Z=W-Y-X
Q=B*m2*Y**2-B*r1*Y*Z+A*mu*W**2+A*de*W*Z+C*(mu+m2)*Y*W+C*de*Y*Z-C*r1*W*Z
Q=sp.expand(Q); v=[W,Y,X]
H=sp.Matrix(3,3,lambda i,j: sp.Rational(1,2)*sp.diff(Q,v[i],v[j]))
Hf=sp.lambdify((A,B,C,mu,de,r1,r2),H,'numpy')
def hmin(par,E,c,N=3000):
    """min over u of h(u) = [aG g(u) + mu S* (u-1)^2/u - max_{W,Y} (quadratic)] / (u-1)^2 * scale"""
    Lh,bv,mu_,r1_,r2_,Lv,bh,mv,de_=par; Ss,Is,Rs,Svs,Ivs=E; aG=bv*Ivs*Ss
    Hm=np.array(Hf(*c,mu_,de_,r1_,r2_),float)
    M=Hm[:2,:2]
    if np.linalg.eigvalsh(M).min()<=0: return -np.inf
    # quadratic in (W,Y) with X = S*(u-1): [W Y] M [W Y]^T + 2 X Hm[:2,2].[W,Y] + Hm[2,2] X^2 - r2 (u-1)/u * Y
    u=np.concatenate([np.geomspace(1e-6,1,N//2,endpoint=False),np.linspace(1,(Lh/mu_)/Ss,N//2)[1:]])
    p=u-1; Xv=Ss*p
    lin=2*np.outer(Hm[:2,2],Xv)+np.outer([0,-r2_],p/u)          # linear coefficient vector b (2 x N); min of z'Mz + b'z = -b'M^{-1}b/4
    Mi=np.linalg.inv(M); qmin=Hm[2,2]*Xv**2-0.25*np.einsum('in,ij,jn->n',lin,Mi,lin)
    g=(np.cbrt(u)-1)**2*(3*np.cbrt(u)**2+2*np.cbrt(u)+1)/u
    tot=aG*g+mu_*Ss*p**2/u+qmin
    return (tot/(p**2*(aG+mu_*Ss))).min()
if __name__=='__main__':
    from scipy.optimize import differential_evolution
    rng=np.random.default_rng(5); ok=0; K=int(sys.argv[1])
    for t in range(K):
        par=list(np.exp(rng.uniform(-2.3,2.3,9))); Lh,bv,mu_,r1_,r2_,Lv,bh,mv,de_=par
        R0=np.sqrt(bv*bh*Lh*Lv/(mu_*mv**2*(mu_+de_+r1_)))
        if R0<=1.05: par[1]*=4/R0**2
        E=eq(par)
        r=differential_evolution(lambda c: -hmin(par,E,[10**c[0],10**c[1],c[2]*10**c[1]],800),[(-8,4),(-8,4),(-3,3)],seed=1,maxiter=100,popsize=15,tol=1e-12)
        h=hmin(par,E,[10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]]); ok+=h>=0
        print(f'set {t}: delta/mu={de_/mu_:.2g} r1/(mu+r2)={r1_/(mu_+r2_):.2g}  best h_min={h:.3g}',flush=True)
    print('certified by 1-D condition (alpha=0):',ok,'/',K)
