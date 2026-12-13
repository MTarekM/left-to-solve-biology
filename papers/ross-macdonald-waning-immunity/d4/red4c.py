import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from red4 import Hf
from lyap4 import eq
def qmin_tri(M,bW,bY,c0,V):
    """min of z'Mz + bW W + bY Y + c0 over triangle with vertices V (3,2,n). vectorised over n."""
    cands=[]
    # vertices
    for k in range(3):
        W,Y=V[k]; cands.append(M[0,0]*W*W+2*M[0,1]*W*Y+M[1,1]*Y*Y+bW*W+bY*Y+c0)
    # edges
    for k in range(3):
        P0=V[k]; D=V[(k+1)%3]-V[k]
        a=M[0,0]*D[0]**2+2*M[0,1]*D[0]*D[1]+M[1,1]*D[1]**2
        b=2*(M[0,0]*P0[0]*D[0]+M[0,1]*(P0[0]*D[1]+P0[1]*D[0])+M[1,1]*P0[1]*D[1])+bW*D[0]+bY*D[1]
        with np.errstate(all='ignore'): s=np.clip(np.where(a>0,-b/(2*a),0),0,1)
        W=P0[0]+s*D[0]; Y=P0[1]+s*D[1]; cands.append(M[0,0]*W*W+2*M[0,1]*W*Y+M[1,1]*Y*Y+bW*W+bY*Y+c0)
    # interior stationary point (only if M PD)
    if np.linalg.eigvalsh(M).min()>0:
        Mi=np.linalg.inv(M); W=-(Mi[0,0]*bW+Mi[0,1]*bY)/2; Y=-(Mi[1,0]*bW+Mi[1,1]*bY)/2
        # inside test via barycentric
        v0=V[1]-V[0]; v1=V[2]-V[0]; v2=np.stack([W,Y])-V[0]
        den=v0[0]*v1[1]-v1[0]*v0[1]; l1=(v2[0]*v1[1]-v1[0]*v2[1])/den; l2=(v0[0]*v2[1]-v2[0]*v0[1])/den
        inside=(l1>=0)&(l2>=0)&(l1+l2<=1)
        val=M[0,0]*W*W+2*M[0,1]*W*Y+M[1,1]*Y*Y+bW*W+bY*Y+c0
        cands.append(np.where(inside,val,np.inf))
    return np.min(cands,0)
def hmin(par,E,c,N=2000):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; Ss,Is,Rs,Svs,Ivs=E; aG=bv*Ivs*Ss; Ns=Ss+Is+Rs; Wmax=Lh/mu-Ns
    Hm=np.array(Hf(*c,mu,de,r1,r2),float)
    umax=(Lh/mu)/Ss
    u=np.concatenate([np.geomspace(1e-6,0.999,N//2),np.linspace(1.001,umax*(1-1e-9),N//2)])
    p=u-1; X=Ss*p
    # -Vdot >= aG g(u) + mu X^2/S + Q(W,Y,X) - r2 X Y / S
    M=Hm[:2,:2]; bW=2*Hm[0,2]*X; bY=2*Hm[1,2]*X - r2*p/u
    g=(np.cbrt(u)-1)**2*(3*np.cbrt(u)**2+2*np.cbrt(u)+1)/u
    c0=aG*g+mu*Ss*p**2/u+Hm[2,2]*X**2
    # feasible triangle: Y>=-R*, Z=W-Y-X>=-I*, W<=Wmax
    one=np.ones_like(u)
    V=np.array([[Wmax*one,-Rs*one],[(X-Is-Rs),-Rs*one],[Wmax*one,Wmax-X+Is]])
    val=qmin_tri(M,bW,bY,c0,V)
    return (val/(p**2*(aG+mu*Ss))).min()
if __name__=='__main__':
    from scipy.optimize import differential_evolution
    rng=np.random.default_rng(5); ok=0; K=int(sys.argv[1])
    for t in range(K):
        par=list(np.exp(rng.uniform(-2.3,2.3,9))); Lh,bv,mu,r1,r2,Lv,bh,mv,de=par
        R0=np.sqrt(bv*bh*Lh*Lv/(mu*mv**2*(mu+de+r1)))
        if R0<=1.05: par[1]*=4/R0**2
        E=eq(par)
        f=lambda c: -hmin(par,E,[10**c[0],10**c[1],c[2]*10**c[1]],600)
        r=differential_evolution(f,[(-8,4),(-8,4),(-3,3)],seed=1,maxiter=120,popsize=15,tol=1e-12)
        h=hmin(par,E,[10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]],6000); ok+=h>=0
        print(f'set {t}: delta/mu={de/mu:.2g} r1/(mu+r2)={r1/(mu+r2):.2g}  h_min={h:.3g}  (A,B,C)=({10**r.x[0]:.3g},{10**r.x[1]:.3g},{r.x[2]*10**r.x[1]:.3g})',flush=True)
    print('certified by constrained 1-D condition (alpha=0):',ok,'/',K)
