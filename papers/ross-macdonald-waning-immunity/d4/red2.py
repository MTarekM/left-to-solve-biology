import numpy as np
def tgrid(umax,N):
    return np.concatenate([np.geomspace(1e-5,0.9995,N),np.linspace(1.0005,umax**(1/3)*(1-1e-12),N)])
def Fmin(e,o,d,s,A,t):
    """exact min over admissible Y of F(u,Y) (scaled by u/p^2), vectorised over t"""
    r1=1-e-d; rho=r1/(e+o); m11=(d/r1**2)*((d+2*e+o)*(e+r1+o)-d*r1); q=d*(2*e+o)/r1
    u=t**3; p=u-1; X=s*p; Ymax=d/e-X+1
    c0=(t-1)**2*(3*t*t+2*t+1)/t**3+e*s*p*p/u; b=p*(A*q*s-o/u); k=A*m11; w=A*e
    lo=-rho*np.ones_like(u); hi=np.maximum(Ymax,lo); br=np.clip(1-X,lo,hi)
    def F(Y): return c0+b*Y+k*Y*Y+w*np.maximum(X+Y-1,0)**2
    c1=np.clip(-b/(2*k),lo,br)                       # piece 1 on [lo,br]
    c2=np.clip(-(b+2*w*(X-1))/(2*(k+w)),br,hi)       # piece 2 on [br,hi]
    val=np.minimum(F(c1),F(c2))
    return val*u/p**2
def hA(e,o,d,s,A,N=4000):
    r1=1-e-d; rho=r1/(e+o); umax=(s+1+rho+d/e)/s
    return Fmin(e,o,d,s,A,tgrid(umax,N)).min()
def window(e,o,d,s,N=3000):
    xs=np.linspace(-12,12,241); v=np.array([hA(e,o,d,s,10**x,N) for x in xs])
    okx=xs[v>0]; return (okx.min(),okx.max(),v.max()) if len(okx) else (None,None,v.max())
if __name__=='__main__':
    import sys; rng=np.random.default_rng(int(sys.argv[1])); K=int(sys.argv[2]); emp=[]
    for k in range(K):
        e=10**rng.uniform(-4,0)*0.9999; d=rng.uniform(0,1-e)*0.9999; o=np.exp(rng.uniform(-4.6,4.6)); s=np.exp(rng.uniform(-4.6,4.6))
        lo,hi,vm=window(e,o,d,s,800)
        if lo is None: emp.append((e,o,d,s,vm))
    print('empty windows:',len(emp),'/',K); np.set_printoptions(precision=4,suppress=False,linewidth=150)
    for r in emp[:12]: print(np.array(r))
