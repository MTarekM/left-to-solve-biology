import numpy as np, sys
from scipy.optimize import differential_evolution
def setup(Lh,bv,mu,r1,r2,Lv,bh,mv):
    N=Lh/mu; Nv=Lv/mv; m1=mu+r1; m2=mu+r2
    return dict(N=N,Nv=Nv,m1=m1,m2=m2,bv=bv,bh=bh,mv=mv,r1=r1)
def samples(P,K=20000,rng=np.random.default_rng(0)):
    N,Nv=P['N'],P['Nv']
    # mixture: uniform on feasible simplex x box, plus log-scaled near boundaries
    u=rng.dirichlet([1,1,1],K); I=N*u[:,0]; R=N*u[:,1]; Iv=Nv*rng.uniform(0,1,K)
    lg=rng.random(K)<0.5
    I=np.where(lg,I*10**rng.uniform(-3,0,K),I); R=np.where(rng.random(K)<0.5,R*10**rng.uniform(-3,0,K),R)
    Iv=np.where(rng.random(K)<0.5,Iv*10**rng.uniform(-3,0,K),Iv)
    I=np.maximum(I,1e-9*N); R=np.maximum(R,1e-9*N); Iv=np.clip(Iv,1e-9*Nv,Nv*(1-1e-9))
    return I,R,Iv
def rows(P,x,I,R,Iv):
    N,Nv,m1,m2,bv,bh,mv,r1=[P[k] for k in['N','Nv','m1','m2','bv','bh','mv','r1']]
    S=N-I-R; Sv=Nv-Iv; L=np.log(np.stack([I,R,Iv]))
    d=np.stack([bv*S*Iv/I-m1, r1*I/R-m2, bh*Sv*I/Iv-mv])
    J=np.zeros((3,3)+I.shape)
    J[0,0]=-bv*Iv-m1-m2; J[0,2]=-bv*S
    J[1,1]=-bv*Iv-m1-bh*I-mv; J[1,2]=-bv*Iv
    J[2,0]=-bh*Sv; J[2,1]=r1; J[2,2]=-m2-bh*I-mv
    al=np.zeros((3,3)); al[1]=x[0:3]; al[2]=x[3:6]; g=x[6:9]; lk=np.array([0,x[9],x[10]])
    lp=lk[:,None]+al@L
    out=[]
    for i in range(3):
        r=J[i,i]+(al[i]-g)@d
        for j in range(3):
            if j!=i: r=r+np.abs(J[i,j])*np.exp(lp[i]-lp[j])
        out.append(r)
    return np.max(out,0)
if __name__=='__main__':
    par=[float(v) for v in sys.argv[1:9]]; P=setup(*par); I,R,Iv=samples(P)
    scale=P['m1']+P['m2']+P['mv']
    f=lambda x: np.max(rows(P,x,I,R,Iv))/scale
    bnd=[(-2,2)]*9+[(-15,15)]*2
    r=differential_evolution(f,bnd,seed=1,maxiter=300,popsize=30,tol=1e-10,polish=True)
    print('max normalized measure',r.fun); print(np.round(r.x,3))
