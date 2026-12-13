import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'d4'))
from lyap4 import eq, field
rng=np.random.default_rng(1); worst_gap=np.inf; worst_rel=0
for t in range(300):
    par=list(np.exp(rng.uniform(-2.3,2.3,9))); Lh,bv,mu,r1,r2,Lv,bh,mv,de=par
    R0=np.sqrt(bv*bh*Lh*Lv/(mu*mv**2*(mu+de+r1)))
    if R0<=1.05: par[1]*=4/R0**2; bv=par[1]
    E=eq(par); Ss,Is,Rs,Svs,Ivs=E; Nv=Lv/mv; A,B,C=np.exp(rng.normal(size=3)); C*=rng.choice([-1,1])
    K=2000; Xs=E[:,None]*np.exp(rng.normal(0,1.5,(5,K))); Xs[4]=np.minimum(Xs[4],Nv*0.9999); Xs[3]=Nv-Xs[4]
    S,I,R,Sv,Iv=Xs; f=field(par,Xs); k=bv*Ivs*Ss/(bh*Svs*Is)
    N=S+I+R; Ns=Ss+Is+Rs; Nd=f[0]+f[1]+f[2]
    vd=(1-Ss/S)*f[0]+(1-Is/I)*f[1]+k*((1-Svs/Sv)*f[3]+(1-Ivs/Iv)*f[4])+A*(N-Ns)*Nd+B*(R-Rs)*f[2]+C*((R-Rs)*Nd+(N-Ns)*f[2])
    X=S-Ss; Y=R-Rs; Wd=N-Ns; Z=I-Is; m2=mu+r2
    Q=B*m2*Y**2-B*r1*Y*Z+A*mu*Wd**2+A*de*Wd*Z+C*(mu+m2)*Y*Wd+C*de*Y*Z-C*r1*Wd*Z
    rest=-vd-(mu*X**2/S-r2*X*Y/S+Q)          # should equal aG * Gtilde >= aG g(u)
    aG=bv*Ivs*Ss; u=S/Ss; g=(np.cbrt(u)-1)**2*(3*np.cbrt(u)**2+2*np.cbrt(u)+1)/u
    worst_gap=min(worst_gap,((rest-aG*g)/(aG*(1+g))).min())
print('min of (aG*Gtilde - aG*g)/scale over 600k states (must be >= ~0):',worst_gap)
