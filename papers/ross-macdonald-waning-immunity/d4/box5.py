"""Whole-box certificate for Theorem 5 in dimensionless parameters (eps, omega, d, sigma); I*=1, a=mu+delta+r1=1."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, time, json
sys.path.insert(0,_os.path.join(_ROOT,'d4')); sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from vregion import I, dn, up, cube, inf
ETA=1e-6
def lbcheck(E,O,D,S,T,A,B,C):
    """E,O,D,S,T intervals (arrays), A,B,C float arrays. returns boolean ok per row."""
    one=1.0
    mu=E; de=D; r1=1-E-D; r2=O; m2=E+O
    rho=r1/m2; Ss=S; Is=1.0; Rs=rho
    Ns=S+1+rho; Wmax=D/E+ETA*(Ns+D/E)
    A_,B_,C_=I(A),I(B),I(C)
    M00=A_*(de+mu)-C_*r1
    M11=B_*(mu+r1+r2)-C_*de
    M01=(-A_*de-B_*r1+C_*de+2*C_*mu+C_*r1+C_*r2)*0.5
    qWX=-A_*de+C_*r1; qYX=B_*r1-C_*de
    det=M00*M11-M01.sq()
    PD=(M00.a>0)&(det.a>0)
    u=cube(T); p=u-1; Xs=Ss*p
    ss=T.sq()+T+1; ug=(T-1).sq()*(3*T.sq()+2*T+1)
    uc0=ug+mu*Ss*p.sq()                        # aG=1
    ubW=u*qWX*Xs; ubY=u*qYX*Xs-r2*p
    V=[(Wmax,-Rs),(Xs-1-Rs,-Rs),(Wmax,Wmax-Xs+1)]
    def uF(W,Y): return u*(M00*W.sq()+2*M01*W*Y+M11*Y.sq())+ubW*W+ubY*Y+uc0
    def edge_lb(P0,P1):
        D0=P1[0]-P0[0]; D1=P1[1]-P0[1]
        cc=uF(*P0); end1=uF(*P1)
        aa=u*(M00*D0.sq()+2*M01*D0*D1+M11*D1.sq())
        bb=u*(2*(M00*P0[0]*D0+M01*(P0[0]*D1+P0[1]*D0)+M11*P0[1]*D1))+ubW*D0+ubY*D1
        lb_concave=np.minimum(cc.a,dn((cc+bb).a+np.minimum(aa.a,0)))
        with np.errstate(all='ignore'):
            aap=np.where(aa.a>0,aa.a,1.0); aab=np.where(aa.a>0,aa.b,1.0)
            s_lo=np.minimum(-bb.b/(2*aap),-bb.b/(2*aab)); s_hi=np.maximum(-bb.a/(2*aap),-bb.a/(2*aab))
            maybe=(s_hi>=-1e-9)&(s_lo<=1+1e-9)
            vert=np.where((aa.a>0)&maybe,dn(cc.a-up(bb.sq().b/dn(4*aap))),inf)
        base=np.where(aa.a>0,np.minimum(np.minimum(cc.a,end1.a),vert),lb_concave)
        # centred bound: expand around float estimate of the minimiser; c*-b*^2/(4a) bounds the min over the whole line
        with np.errstate(all='ignore'):
            am=(aa.a+aa.b)/2; bm=(bb.a+bb.b)/2
            sc_=np.clip(np.where(am>0,-bm/(2*np.where(am>0,am,1)),0.0),0,1)
            Pc=(P0[0]+D0*sc_,P0[1]+D1*sc_)
            c2=uF(*Pc)
            b2=u*(2*(M00*Pc[0]*D0+M01*(Pc[0]*D1+Pc[1]*D0)+M11*Pc[1]*D1))+ubW*D0+ubY*D1
            cen=np.where(aa.a>0,dn(c2.a-up(b2.sq().b/dn(4*aap))),-inf)
        return np.maximum(base,cen)
    ok=PD.copy()
    for k in range(3):
        lb=np.maximum(edge_lb(V[k],V[(k+1)%3]),edge_lb(V[(k+1)%3],V[k])); ok&=lb>0
    with np.errstate(all='ignore'):
        detp=I(np.where(PD,det.a,1.0),np.where(PD,det.b,1.0))
        iW=-((M11*ubW-M01*ubY)/(detp*2)); iY=-((M00*ubY-M01*ubW)/(detp*2))
        excl=(iY.b<(-Rs*u).a)|((iW-iY-u*Xs).b<(-u).a)|(iW.a>(u*Wmax).b)
        upos=u.a>0
        Us=I(np.where(upos,u.a,1.0),np.where(upos,u.b,1.0))
        bWp=qWX*Ss; bYp=qYX*Ss-r2/Us
        quadMi=(M11*bWp.sq()-2*M01*bWp*bYp+M00*bYp.sq())/detp
        sc=(3*T.sq()+2*T+1)/ss.sq()+mu*Ss-Us*quadMi*0.25
    ok&=excl|(upos&(sc.a>0))
    return ok
def Tmax_of(Ea,Da,Sa,Oa):
    # u <= (Lh/mu)(1+eta)/S*,  Lh/mu = N*+d/eps <= sigma+1+rho+d/eps ; bound with box corners
    rho_hi=(1-Ea-Da)/(Ea+Oa)
    return ((Sa+1+rho_hi+Da/Ea)*(1+ETA)/Sa)  # crude upper (uses box lows where increasing); refined per box below
def cert_box(box,ABC,cap=3_000_000):
    """box = [e0,e1, lo0,lo1 (log omega), d0,d1, ls0,ls1 (log sigma)]"""
    e0,e1,o0,o1,d0,d1,s0,s1=box
    if e1+d1>=1: return 'INFEASIBLE'
    Ohi=np.exp(o1); Olo=np.exp(o0); Slo=np.exp(s0); Shi=np.exp(s1)
    umax=((Shi+1+(1-e0-d0)/(e0+Olo)+d1/e0)*(1+ETA)/Slo); Tmax=up(umax**(1/3.)*(1+1e-9))
    P=np.array([[e0,e1,o0,o1,d0,d1,s0,s1,0.0,1.0],[e0,e1,o0,o1,d0,d1,s0,s1,1.0,Tmax]])
    spans=np.array([e1-e0,o1-o0,d1-d0,s1-s0,Tmax]); spans=np.where(spans>0,spans,np.inf)
    A,B,C=ABC; total=0
    while len(P):
        total+=len(P)
        if total>cap: return 'OPEN'
        n=len(P)
        Ei=I(P[:,0],P[:,1]); Di=I(P[:,4],P[:,5]); Ti=I(P[:,8],P[:,9])
        Oi=I(dn(dn(dn(dn(np.exp(P[:,2]))))),up(up(up(up(np.exp(P[:,3]))))))
        Si=I(dn(dn(dn(dn(np.exp(P[:,6]))))),up(up(up(up(np.exp(P[:,7]))))))
        ok=lbcheck(Ei,Oi,Di,Si,Ti,np.full(n,A),np.full(n,B),np.full(n,C))
        P=P[~ok]
        if not len(P): return 'CERTIFIED'
        W=np.stack([(P[:,1]-P[:,0])/P[:,1],(P[:,3]-P[:,2]),(P[:,5]-P[:,4])/np.maximum(P[:,5],1e-300),(P[:,7]-P[:,6]),(P[:,9]-P[:,8])],1)
        if W.max(1).min()<1e-9: return 'FAILED'
        k=W.argmax(1); L=P.copy(); R=P.copy()
        for j in range(5):
            sel=k==j; m=(P[sel,2*j]+P[sel,2*j+1])/2; L[sel,2*j+1]=m; R[sel,2*j]=m
        P=np.vstack([L,R])
    return 'CERTIFIED'
def phys(E,O,D,S):
    rho=(1-E-D)/(E+O); n=S+1+rho
    return [E*n+D,1/S,E,1-E-D,O,2.0,1.0,1.0,D]
def choose_ABC(E,O,D,S):
    from red4c import hmin
    from lyap4 import eq
    from scipy.optimize import differential_evolution
    par=phys(E,O,D,S); Eq=np.array([S,1.0,(1-E-D)/(E+O),1.0,1.0])
    r=differential_evolution(lambda c:-hmin(par,Eq,[10**c[0],10**c[1],c[2]*10**c[1]],300),[(-6,6),(-6,6),(-3,3)],seed=1,maxiter=60,popsize=12,tol=1e-12)
    return [10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]], -r.fun
if __name__=='__main__':
    # smoke test: a point box and a small box
    E,O,D,S=0.2,1.0,0.1,1.0
    abc,h=choose_ABC(E,O,D,S); print('ABC',abc,'grid h',h)
    t=time.time(); print(cert_box([E,E,np.log(O),np.log(O),D,D,np.log(S),np.log(S)],abc), time.time()-t)
    t=time.time(); print(cert_box([0.19,0.21,np.log(0.95),np.log(1.05),0.09,0.11,np.log(0.95),np.log(1.05)],abc), time.time()-t)
