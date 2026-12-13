"""Rigorous certificate for Theorem 5 at a given parameter set (delta>=0).
Outward-rounded float interval arithmetic; equilibrium enclosed with mpmath interval arithmetic."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, mpmath as mp
sys.path.insert(0,_os.path.join(_ROOT,'rig'))
from vregion import I, dn, up, cube, inf
mp.mp.dps=50
def enclose_eq(par):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=[mp.mpf(x) for x in par]
    Nv=Lv/mv; a=mu+de+r1; m2=mu+r2
    iv=mp.iv; iv.dps=50
    P=[iv.mpf(str(x)) if False else iv.mpf(mp.mpf(x)) for x in par]
    iLh,ibv,imu,ir1,ir2,iLv,ibh,imv,ide=P; iNv=iLv/imv; ia=imu+ide+ir1; im2=imu+ir2
    def F(x):
        x=iv.mpf(x); Iv=ibh*iNv*x/(ibh*x+imv); S=ia*x/(ibv*Iv); R=ir1*x/im2
        return iLh-ibv*Iv*S-imu*S+ir2*R
    # float root then tight bracket verified by interval signs
    f=lambda x: (lambda Iv: Lh-bv*Iv*(a*x/(bv*Iv))-mu*(a*x/(bv*Iv))+r2*r1*x/m2)(bh*Nv*x/(bh*x+mv))
    x0=mp.findroot(f,(mp.mpf('1e-30'),Lh/(mu+de)),solver='anderson') if False else None
    lo,hi=mp.mpf('1e-40'),Lh/(mu+de)
    for _ in range(400):
        m=(lo+hi)/2
        if f(m)>0: lo=m
        else: hi=m
    lo,hi=lo*(1-mp.mpf('1e-30')),hi*(1+mp.mpf('1e-30'))
    Flo,Fhi=F(lo),F(hi); assert Flo.a>0 and Fhi.b<0, 'bracket not verified'
    Ii=iv.mpf([lo,hi]); Ivi=ibh*iNv*Ii/(ibh*Ii+imv); Si=ia*Ii/(ibv*Ivi); Ri=ir1*Ii/im2
    return Si,Ii,Ri,Ivi,ibv
def toI(x):  # mpmath interval -> float interval (outward)
    return I(np.array(dn(float(mp.mpf(x.a)))),np.array(up(float(mp.mpf(x.b)))))
def certify(par,c,eta_rel=1e-6,cap=2_000_000,verbose=True):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; A,B,C=c
    Sm,Im,Rm,Ivm,ibv=enclose_eq(par)
    Ss,Is,Rs=toI(Sm),toI(Im),toI(Rm)
    aG=toI(ibv*Ivm*Sm)
    Ns=Ss+Is+Rs; Wmax=(Lh/mu)*(1+eta_rel)-Ns          # N <= Lh/mu (+eta)
    m2=mu+r2
    # Hessian/2 of Q in (W,Y,X) with Z=W-Y-X  (exact rational combos of floats -> intervals)
    def Iv_(x): return I(np.array(dn(x)),np.array(up(x)))
    A_,B_,C_,mu_,de_,r1_,m2_=[I(np.array(float(v))) for v in (A,B,C,mu,de,r1,m2)]
    # Q = B m2 Y^2 - B r1 Y Z + A mu W^2 + A de W Z + C(mu+m2) Y W + C de Y Z - C r1 W Z ; Z=W-Y-X
    # collect: coefficients
    qWW=A_*mu_+A_*de_-C_*r1_
    qYY=B_*m2_+B_*r1_-C_*de_
    qXX=I(np.array(0.0))
    qWY=(-B_*r1_+(-1)*A_*de_+C_*(mu_+m2_)+C_*de_+C_*r1_)   # coefficient of W*Y
    qWX=(-1)*A_*de_+C_*r1_                                  # coefficient of W*X
    qYX=B_*r1_-C_*de_                                       # coefficient of Y*X
    # M=[[qWW,qWY/2],[qWY/2,qYY]] ; b_lin from X: W*(qWX X) + Y*(qYX X)
    M00,M11,M01=qWW,qYY,qWY*0.5
    det=M00*M11-M01.sq()
    PD=(M00.a>0) and (det.a>0)
    umax=up((Lh/mu)*(1+eta_rel)/float(Ss.a))
    Tmax=up(up(umax**(1/3.))*(1+1e-12))
    boxes=np.array([[0.0,Tmax]]); total=0
    while len(boxes):
        total+=len(boxes)
        if total>cap: return 'UNDECIDED',total,boxes[:3]
        T=I(boxes[:,0],boxes[:,1]); u=cube(T); p=u-1; Xs=Ss*p
        ss=T.sq()+T+1; ug=(T-1).sq()*(3*T.sq()+2*T+1)                 # u*g(u)
        uc0=aG*ug+mu_*Ss*p.sq()                                         # u*(aG g + mu S* p^2/u)   (qXX=0)
        ubW=u*qWX*Xs; ubY=u*qYX*Xs-I(np.array(float(r2)))*p             # u*(linear coeffs)
        one=I(np.ones(len(boxes)))
        V=[(Wmax*one,(-1)*Rs*one),(Xs-Is-Rs,(-1)*Rs*one),(Wmax*one,Wmax-Xs+Is)]
        def uF(W,Y): return u*(M00*W.sq()+2*M01*W*Y+M11*Y.sq())+ubW*W+ubY*Y+uc0
        ok=np.ones(len(boxes),bool)
        def edge_lb(P0,P1):
            D=(P1[0]-P0[0],P1[1]-P0[1])
            cc=uF(*P0)
            aa=u*(M00*D[0].sq()+2*M01*D[0]*D[1]+M11*D[1].sq())
            bb=u*(2*(M00*P0[0]*D[0]+M01*(P0[0]*D[1]+P0[1]*D[0])+M11*P0[1]*D[1]))+ubW*D[0]+ubY*D[1]
            end1=uF(*P1)
            lb_concave=np.minimum(cc.a,dn((cc+bb).a+np.minimum(aa.a,0)))
            with np.errstate(all='ignore'):
                aap=np.where(aa.a>0,aa.a,1.0); aab=np.where(aa.a>0,aa.b,1.0)
                s_lo=np.minimum(-bb.b/(2*aap),-bb.b/(2*aab)); s_hi=np.maximum(-bb.a/(2*aap),-bb.a/(2*aab))
                maybe_in=(s_hi>=-1e-9)&(s_lo<=1+1e-9)
                vert=np.where((aa.a>0)&maybe_in,dn(cc.a-up((bb.sq()).b/dn(4*aap))),inf)
            lb_convex=np.minimum(np.minimum(cc.a,end1.a),vert)
            return np.where(aa.a>0,lb_convex,lb_concave)
        for k in range(3):
            lb=np.maximum(edge_lb(V[k],V[(k+1)%3]),edge_lb(V[(k+1)%3],V[k]))
            ok&=lb>0; DBG_e=DBG_e+[(lb<=0).sum()] if 'DBG_e' in dir() else [(lb<=0).sum()]
        # interior stationary point
        if PD:
            # stationary point z* = -M^{-1} b /2 ; u-scaled: u z* = -M^{-1}(u b)/2
            iW=-((M11*ubW-M01*ubY)/(det*2)); iY=-((M00*ubY-M01*ubW)/(det*2))   # = u*W*, u*Y*
            excl=(iY.b< ((-1)*Rs*u).a) | ((iW-iY-u*Xs).b < ((-1)*Is*u).a) | (iW.a > (u*Wmax).b)
            # scaled interior value (valid when u>0): u F*/p^2 = aG*(3t^2+2t+1)/ss^2 + mu S* - u*(b/p)' M^-1 (b/p) /4
            with np.errstate(all='ignore'):
                upos=u.a>0
                Us=I(np.where(upos,u.a,1.0),np.where(upos,u.b,1.0))
                bWp=qWX*Ss; bYp=qYX*Ss-I(np.array(float(r2)))/Us
                quadMi=(M11*bWp.sq()-2*M01*bWp*bYp+M00*bYp.sq())/det
                sc=aG*(3*T.sq()+2*T+1)/ss.sq()+mu_*Ss-Us*quadMi*0.25
            intok=excl|(upos&(sc.a>0))
            ok&=intok; DBG=(DBG_e[-3:],(~intok).sum())
        else:
            return 'M not positive definite',0,None
        if verbose=='debug' and total>200000:
            print('stuck t',boxes[~ok][:4],'edge/int diag', DBG); return 'DBG',0,0
        bad=boxes[~ok]
        if len(bad)==0: break
        w=bad[:,1]-bad[:,0]
        if w.min()<1e-13: return 'FAILED',total,bad[w.argmin()]
        m=(bad[:,0]+bad[:,1])/2
        boxes=np.concatenate([np.stack([bad[:,0],m],1),np.stack([m,bad[:,1]],1)])
    return 'CERTIFIED',total,None
if __name__=='__main__':
    par=[float(x) for x in sys.argv[1:10]]; c=[float(x) for x in sys.argv[10:13]]
    print(certify(par,c))
