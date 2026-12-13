import numpy as np, sys
from scipy.optimize import brentq, differential_evolution
def eq(par):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; Nv=Lv/mv; a=mu+de+r1; m2=mu+r2
    # I* solves: S from I-eq, with Iv(I), R=r1 I/m2, S-eq
    def F(I):
        Iv=bh*Nv*I/(bh*I+mv); S=a*I/(bv*Iv); R=r1*I/m2
        return Lh-bv*Iv*S-mu*S+r2*R
    g=np.geomspace(1e-9,Lh/(mu+de)*(1-1e-9),4000); v=np.array([F(x) for x in g]); i=np.where(np.sign(v[:-1])!=np.sign(v[1:]))[0][0]
    I=brentq(F,g[i],g[i+1]); Iv=bh*Nv*I/(bh*I+mv); return np.array([a*I/(bv*Iv),I,r1*I/m2,Nv-Iv,Iv])
def field(par,X):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; S,I,R,Sv,Iv=X
    return np.stack([Lh-bv*Iv*S-mu*S+r2*R, bv*Iv*S-(mu+de+r1)*I, r1*I-(r2+mu)*R, Lv-bh*Sv*I-mv*Sv, bh*Sv*I-mv*Iv])
def samples(par,E,K,rng):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; Nv=Lv/mv
    Z=E[:,None]*np.exp(rng.normal(0,1.5,(5,K)))
    near=E[:,None]*(1+0.05*rng.normal(size=(5,K)))
    Z=np.where(rng.random(K)<0.3,np.abs(near),Z)
    Iv=np.minimum(Z[4],Nv*0.9999); Z[3]=Nv-Iv; Z[4]=Iv   # vector total at its limit
    N=Z[0]+Z[1]+Z[2]; ok=N<=Lh/mu
    return Z[:,ok]
def vdot(par,E,X,c):
    # V = W_S+W_I+k(W_Sv+W_Iv) + A/2 (N-N*)^2 + B/2 (R-R*)^2 + C (R-R*)(N-N*) + al W_R
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; S,I,R,Sv,Iv=X; Ss,Is,Rs,Svs,Ivs=E
    k=bv*Ivs*Ss/(bh*Svs*Is); A,B,C,al=c
    f=field(par,X); N=S+I+R; Ns=Ss+Is+Rs; Nd=f[0]+f[1]+f[2]
    v=(1-Ss/S)*f[0]+(1-Is/I)*f[1]+k*((1-Svs/Sv)*f[3]+(1-Ivs/Iv)*f[4])+A*(N-Ns)*Nd+B*(R-Rs)*f[2]+C*((R-Rs)*Nd+(N-Ns)*f[2])+al*(1-Rs/R)*f[2]
    dist=((X-E[:,None])/E[:,None])**2
    return v/dist.sum(0)
if __name__=='__main__':
    par=[float(v) for v in sys.argv[1:10]]; E=eq(par); X=samples(par,E,20000,np.random.default_rng(0))
    sc=np.abs(field(par,E[:,None]*1.1)).max()
    obj=lambda c: np.max(vdot(par,E,X,[10**c[0]-1e-12 if c[0]>-11 else 0,10**c[1],c[2]*10**c[1],10**c[3]]))
    r=differential_evolution(obj,[(-12,3),(-12,3),(-1,1),(-12,3)],seed=1,maxiter=200,popsize=20,tol=1e-12)
    print('E*',np.round(E,3)); print('best max Vdot/dist^2:',r.fun,' params',np.round(r.x,3))
    print('classical only:',np.max(vdot(par,E,X,[0,0,0,0])))
