"""Theorem 5 box certificate with mean-value (first-order) enclosures via interval forward-mode AD."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, time
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from vregion import I, dn, up, inf
ETA=1e-6; NV=5
def iexp(x):
    return I(dn(dn(dn(dn(np.exp(x.a))))),up(up(up(up(np.exp(x.b))))))
class DI:
    __slots__=('v','g')
    def __init__(s,v,g): s.v=v; s.g=g
    @staticmethod
    def c(x,n):  # constant
        x=x if isinstance(x,I) else I(np.broadcast_to(np.asarray(x,float),(n,)).copy())
        z=I(np.zeros(n)); return DI(x,[z]*NV)
    def _w(s,o):
        if isinstance(o,DI): return o
        return DI.c(o,len(np.atleast_1d(s.v.a)))
    def __add__(s,o): o=s._w(o); return DI(s.v+o.v,[a+b for a,b in zip(s.g,o.g)])
    __radd__=__add__
    def __sub__(s,o): o=s._w(o); return DI(s.v-o.v,[a-b for a,b in zip(s.g,o.g)])
    def __rsub__(s,o): return s._w(o)-s
    def __neg__(s): return DI(-s.v,[-a for a in s.g])
    def __mul__(s,o): o=s._w(o); return DI(s.v*o.v,[a*o.v+b*s.v for a,b in zip(s.g,o.g)])
    __rmul__=__mul__
    def __truediv__(s,o):
        o=s._w(o); q=s.v/o.v; return DI(q,[(a-q*b)/o.v for a,b in zip(s.g,o.g)])
    def __rtruediv__(s,o): return s._w(o)/s
    def sq(s): return DI(s.v.sq(),[2*s.v*a for a in s.g])
    def cube(s): v2=s.v.sq(); return DI(v2*s.v,[3*v2*a for a in s.g])
    def exp(s): e=iexp(s.v); return DI(e,[e*a for a in s.g])
class P:  # plain interval wrapper with same API
    def __init__(s,v): s.v=v
def pexp(x): return iexp(x) if isinstance(x,I) else x.exp()
def pcube(x): return x.cube() if isinstance(x,DI) else (lambda r: I(dn(dn(r.a)),up(up(r.b))))(x.cube())
def smooth(E,LO,D,LS,T,A,B,C,SC):
    """all smooth quantities; works for I or DI inputs. SC: dict of float arrays (edge centre params)."""
    O=pexp(LO); S=pexp(LS)
    mu=E; de=D; r1=1-E-D; r2=O; m2=E+O; rho=r1/m2; Rs=rho
    Ns=S+1+rho; Wmax=D/E+ETA*(Ns+D/E)
    M00=A*(de+mu)-C*r1; M11=B*(mu+r1+r2)-C*de; M01=(-A*de-B*r1+C*de+2*C*mu+C*r1+C*r2)*0.5
    qWX=-A*de+C*r1; qYX=B*r1-C*de; det=M00*M11-M01.sq()
    u=pcube(T); p=u-1; Xs=S*p; ss=T.sq()+T+1
    ug=(T-1).sq()*(3*T.sq()+2*T+1); uc0=ug+mu*S*p.sq()
    ubW=u*qWX*Xs; ubY=u*qYX*Xs-r2*p
    V=[(Wmax,-Rs),(Xs-1-Rs,-Rs),(Wmax,Wmax-Xs+1)]
    def uF(W,Y): return u*(M00*W.sq()+2*M01*W*Y+M11*Y.sq())+ubW*W+ubY*Y+uc0
    out={'M00':M00,'det':det,'u':u}
    for k in range(3):
        for o in (0,1):
            P0=V[k] if o==0 else V[(k+1)%3]; P1=V[(k+1)%3] if o==0 else V[k]
            D0=P1[0]-P0[0]; D1=P1[1]-P0[1]
            out[f'cc{k}{o}']=uF(*P0); out[f'en{k}{o}']=uF(*P1)
            out[f'aa{k}{o}']=u*(M00*D0.sq()+2*M01*D0*D1+M11*D1.sq())
            out[f'bb{k}{o}']=u*(2*(M00*P0[0]*D0+M01*(P0[0]*D1+P0[1]*D0)+M11*P0[1]*D1))+ubW*D0+ubY*D1
            if SC is not None:
                s_=SC[f'{k}{o}']; Pc=(P0[0]+D0*s_,P0[1]+D1*s_)
                out[f'c2{k}{o}']=uF(*Pc)
                out[f'b2{k}{o}']=u*(2*(M00*Pc[0]*D0+M01*(Pc[0]*D1+Pc[1]*D0)+M11*Pc[1]*D1))+ubW*D0+ubY*D1
    # interior (u-scaled stationary point needs det>0; use numerators and compare signs with det>0 multiplied)
    nW=-(M11*ubW-M01*ubY); nY=-(M00*ubY-M01*ubW)          # = 2 det * (u W*), 2 det*(u Y*)
    out['gY']=nY+2*det*Rs*u            # Y*>=-R*  <=> gY>=0  (det>0, u>0)
    out['gZ']=nW-nY-2*det*u*Xs+2*det*u # Z*>=-1
    out['gW']=2*det*u*Wmax-nW          # W*<=Wmax
    bWp=qWX*S; ubYp=u*qYX*S-r2         # u*(b/p)_Y
    out['scn']=4*det*u*((3*T.sq()+2*T+1)/ss.sq()+mu*S)-(u*M11*bWp.sq()*u-2*M01*bWp*ubYp*u+M00*ubYp.sq())  # = 4 det u^2 * sc ... sign of sc when det,u>0
    return out
def enclose(box,T,A,B,C,SC):
    """box arrays (n,8): e0 e1 lo0 lo1 d0 d1 ls0 ls1 ; T interval arrays. returns dict of intervals (naive ∩ mean-value)."""
    n=len(box); lo=[box[:,0],box[:,2],box[:,4],box[:,6],T.a]; hi=[box[:,1],box[:,3],box[:,5],box[:,7],T.b]
    Ai,Bi,Ci=I(np.full(n,A)),I(np.full(n,B)),I(np.full(n,C))
    naive=smooth(*[I(l,h) for l,h in zip(lo,hi)],Ai,Bi,Ci,SC)
    cen=[(l+h)/2 for l,h in zip(lo,hi)]; rad=[I(-up(np.maximum(h-c,c-l)),up(np.maximum(h-c,c-l))) for l,h,c in zip(lo,hi,cen)]
    cv=smooth(*[I(c) for c in cen],Ai,Bi,Ci,SC)
    z=I(np.zeros(n)); one=I(np.ones(n))
    dv=[DI(I(l,h),[one if j==i else z for j in range(NV)]) for i,(l,h) in enumerate(zip(lo,hi))]
    dd=smooth(*dv,DI.c(Ai,n),DI.c(Bi,n),DI.c(Ci,n),SC)
    out={}
    for k in naive:
        mv=cv[k]
        for i in range(NV): mv=mv+dd[k].g[i]*rad[i]
        a=np.maximum(naive[k].a,mv.a); b=np.minimum(naive[k].b,mv.b)
        out[k]=I(a,b)
    return out
def check(box,T,A,B,C):
    n=len(box)
    # float centre estimate of edge minimisers
    pre=enclose(box,T,A,B,C,None)
    SC={}
    for k in range(3):
        for o in (0,1):
            am=(pre[f'aa{k}{o}'].a+pre[f'aa{k}{o}'].b)/2; bm=(pre[f'bb{k}{o}'].a+pre[f'bb{k}{o}'].b)/2
            with np.errstate(all='ignore'): SC[f'{k}{o}']=np.clip(np.where(am>0,-bm/(2*np.where(am>0,am,1)),0),0,1)
    q=enclose(box,T,A,B,C,SC)
    ok=(q['M00'].a>0)&(q['det'].a>0)
    for k in range(3):
        best=np.full(n,-inf)
        for o in (0,1):
            cc,en,aa,bb,c2,b2=[q[f'{x}{k}{o}'] for x in ('cc','en','aa','bb','c2','b2')]
            with np.errstate(all='ignore'):
                aap=np.where(aa.a>0,aa.a,1.0); aab=np.where(aa.a>0,aa.b,1.0)
                s_lo=np.minimum(-bb.b/(2*aap),-bb.b/(2*aab)); s_hi=np.maximum(-bb.a/(2*aap),-bb.a/(2*aab))
                maybe=(s_hi>=-1e-9)&(s_lo<=1+1e-9)
                vert=np.where((aa.a>0)&maybe,dn(cc.a-up(bb.sq().b/dn(4*aap))),inf)
                conc=np.minimum(cc.a,dn((cc+bb).a+np.minimum(aa.a,0)))
                base=np.where(aa.a>0,np.minimum(np.minimum(cc.a,en.a),vert),conc)
                cenb=np.where(aa.a>0,dn(c2.a-up(b2.sq().b/dn(4*aap))),-inf)
            best=np.maximum(best,np.maximum(base,cenb))
        ok&=best>0
    upos=q['u'].a>0
    excl=(q['gY'].b<0)|(q['gZ'].b<0)|(q['gW'].b<0)
    ok&=upos&(excl|(q['scn'].a>0)) | (~upos & excl)
    return ok
def cert_box(box8,ABC,cap=4_000_000,tmax=None):
    e0,e1,o0,o1,d0,d1,s0,s1=box8
    if e1+d1>=1: return 'INFEASIBLE',0
    Olo=np.exp(o0); Slo=np.exp(s0); Shi=np.exp(s1)
    umax=((Shi+1+(1-e0-d0)/(e0+Olo)+d1/e0)*(1+ETA)*(1+1e-12)/Slo); Tmax=up(umax**(1/3.)*(1+1e-9))
    P=np.array([[e0,e1,o0,o1,d0,d1,s0,s1,0.0,1.0],[e0,e1,o0,o1,d0,d1,s0,s1,1.0,Tmax]]); total=0
    A,B,C=ABC
    while len(P):
        total+=len(P)
        if total>cap: return 'OPEN',total
        ok=check(P[:,:8],I(P[:,8],P[:,9]),A,B,C)
        P=P[~ok]
        if not len(P): break
        W=np.stack([(P[:,1]-P[:,0])/P[:,1],(P[:,3]-P[:,2]),(P[:,5]-P[:,4])/np.maximum(P[:,5],1e-300),(P[:,7]-P[:,6]),(P[:,9]-P[:,8])],1)
        if W.max(1).min()<1e-10: return 'FAILED',total
        k=W.argmax(1); L=P.copy(); R=P.copy()
        for j in range(5):
            sel=k==j; m=(P[sel,2*j]+P[sel,2*j+1])/2; L[sel,2*j+1]=m; R[sel,2*j]=m
        P=np.vstack([L,R])
    return 'CERTIFIED',total
if __name__=='__main__':
    abc=[5.707402687850716,0.657135659746861,1.1690964778476562]
    for w in [0.002,0.02,0.1,0.3]:
        t=time.time(); print(w, cert_box([0.2-w*0.2,0.2+w*0.2,np.log(1-w),np.log(1+w),0.1-w*0.1,0.1+w*0.1,np.log(1-w),np.log(1+w)],abc,cap=1_500_000), round(time.time()-t,1),flush=True)
