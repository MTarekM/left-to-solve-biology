import numpy as np, sys, time
inf=np.inf
def dn(x): return np.nextafter(x,-inf)
def up(x): return np.nextafter(x,inf)
class I:
    __slots__=('a','b')
    def __init__(s,a,b=None): s.a=np.asarray(a,float); s.b=s.a if b is None else np.asarray(b,float)
    def __add__(s,o): o=o if isinstance(o,I) else I(o); return I(dn(s.a+o.a),up(s.b+o.b))
    __radd__=__add__
    def __sub__(s,o): o=o if isinstance(o,I) else I(o); return I(dn(s.a-o.b),up(s.b-o.a))
    def __rsub__(s,o): return I(o)-s
    def __neg__(s): return I(-s.b,-s.a)
    def __mul__(s,o):
        o=o if isinstance(o,I) else I(o); c=np.stack([s.a*o.a,s.a*o.b,s.b*o.a,s.b*o.b]); return I(dn(c.min(0)),up(c.max(0)))
    __rmul__=__mul__
    def __truediv__(s,o):
        o=o if isinstance(o,I) else I(o)
        assert np.all((o.a>0)|(o.b<0)), 'division by interval containing 0'
        c=np.stack([s.a/o.a,s.a/o.b,s.b/o.a,s.b/o.b]); return I(dn(c.min(0)),up(c.max(0)))
    def __rtruediv__(s,o): return I(o)/s
    def sq(s):
        lo=np.where((s.a<=0)&(s.b>=0),0.0,np.minimum(s.a*s.a,s.b*s.b)); return I(dn(lo),up(np.maximum(s.a*s.a,s.b*s.b)))
    def cube(s): return I(dn(dn(s.a*s.a)*s.a) if False else dn(s.a*s.a*s.a),up(s.b*s.b*s.b)) # monotone (t>=0); 2 roundings -> widen 2ulp
def cube(T): r=T.cube(); return I(dn(dn(r.a)),up(up(r.b)))
def hlow(E,O,S,T):
    """rigorous lower bound of u*H/p^2 (H = g + eps*sig*p^2/u - max_q), vectorised"""
    rho=(1-E)/(O+E); n=S+1+rho; wr=O*rho; Q=O*(1+O)*(1-E)/((O+E).sq()*n)
    u=cube(T); ss=T.sq()+T+1; p=1-u
    ug=(3*T.sq()+2*T+1)/ss.sq()                      # u*g/p^2, bounded
    w=1-S*u/n
    Bu=wr*w*p                                         # u*B
    d=Bu-2*Q*u                                        # sign of B-2Q
    low=T.b<=1
    with np.errstate(all='ignore'):
        # branch1: u*M1/p^2 = wr^2 w^2/(4 Q u)
        num=(O*(1-E)*n*w.sq()).b; den=dn((4*(1+O)).a*u.a)
        uM1=np.where(den>0,up(up(num/np.where(den>0,den,1))),inf)
        # branch2 (u<1): u*(B-Q)/p^2 = (Bu - Q u)/p^2
        pp=p.sq(); num2=up(Bu.b-dn(Q.a*u.a))
        uM2=np.where(pp.a>0,up(up(num2/np.where(pp.a>0,pp.a,1))),inf)
    Mub=np.where(low&(d.b<=0),uM1,np.where(low&(d.a>0),uM2,np.where(low,np.maximum(uM1,uM2),uM1)))
    val=ug+E*S
    return dn(val.a-Mub)
def run(Ea,Eb,Oa,Ob,Sa,Sb,t0=0.0,maxit=60,batch=None,cap=4_000_000):
    Tmax=up((1+(1+(1-Ea)/(Oa+Ea))/Sa)**(1/3.)*1.000001)
    # boxes: columns e0,e1,lo0,lo1,ls0,ls1,t0,t1  (omega,sigma split geometrically)
    B=np.array([[Ea,Eb,np.log(Oa),np.log(Ob),np.log(Sa),np.log(Sb),t0,1.0],[Ea,Eb,np.log(Oa),np.log(Ob),np.log(Sa),np.log(Sb),1.0,Tmax]])
    total=0; tt=time.time(); spans=np.array([Eb-Ea,np.log(Ob/Oa)+1e-300,np.log(Sb/Sa)+1e-300,Tmax])
    for it in range(400):
        if len(B)==0: return 'CERTIFIED',total,time.time()-tt
        total+=len(B)
        # omega, sigma intervals from log-box endpoints: use exp then widen 4 ulps (exp not guaranteed correctly rounded)
        Oi=I(dn(dn(dn(dn(np.exp(B[:,2]))))),up(up(up(up(np.exp(B[:,3]))))))
        Si=I(dn(dn(dn(dn(np.exp(B[:,4]))))),up(up(up(up(np.exp(B[:,5]))))))
        lb=hlow(I(B[:,0],B[:,1]),Oi,Si,I(B[:,6],B[:,7]))
        B=B[~(lb>=0)]
        if len(B)==0: continue
        if len(B)>cap or total>8*cap: return 'TOO MANY',total,B[:3]
        wd=np.stack([(B[:,1]-B[:,0])/spans[0],(B[:,3]-B[:,2])/spans[1],(B[:,5]-B[:,4])/spans[2],(B[:,7]-B[:,6])/spans[3]],1)
        if wd.max(1).min()<1e-9: return 'FAILED',total,B[wd.max(1).argmin()]
        k=wd.argmax(1); L=B.copy(); R=B.copy()
        for j in range(4):
            sel=k==j; m=(B[sel,2*j]+B[sel,2*j+1])/2; L[sel,2*j+1]=m; R[sel,2*j]=m
        B=np.vstack([L,R])
    return 'UNDECIDED',total,len(B)
if __name__=='__main__':
    print(run(*[float(x) for x in sys.argv[1:7]]))
