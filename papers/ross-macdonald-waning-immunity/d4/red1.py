import numpy as np
def reduced(e,o,d,s,A,N=20000,detail=False):
    """exact min over (W,Y) for the diagonal family, as function of u; returns min over u of value/p^2 (scaled by u)."""
    mu=e; r1=1-e-d; rho=r1/(e+o); Wm=d/e
    m11=(d/r1**2)*((d+2*e+o)*(e+r1+o)-d*r1); q=d*(2*e+o)/r1
    umax=(s+1+rho+d/e)/s
    t=np.concatenate([np.linspace(1e-4,0.999,N),np.linspace(1.001,umax**(1/3)*(1-1e-12),N)]); u=t**3; p=u-1; X=s*p
    Ymax=Wm-X+1; ok=Ymax>=-rho
    # f(Y) = c0 + b Y + k Y^2 + A mu ((X+Y-1)_+)^2 on [-rho, Ymax]
    c0=(t-1)**2*(3*t*t+2*t+1)/t**3+mu*s*p*p/u; b=p*(A*q*s-o/u); k=A*m11
    Ys=np.linspace(0,1,201)[:,None]
    Y=-rho+Ys*(np.maximum(Ymax,-rho)+rho)
    f=c0+b*Y+k*Y*Y+A*mu*np.maximum(X+Y-1,0)**2
    # refine: also exact unconstrained vertex of first piece
    yv=np.clip(-b/(2*k),-rho,np.minimum(Ymax,1-X)); fv=c0+b*yv+k*yv*yv+A*mu*np.maximum(X+yv-1,0)**2
    fm=np.minimum(f.min(0),fv)
    val=fm*u/p**2
    i=val.argmin()
    return (val[i],u[i]) if detail else val[i]
