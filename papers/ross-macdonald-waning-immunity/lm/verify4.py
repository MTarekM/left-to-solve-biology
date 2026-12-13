import numpy as np
rng=np.random.default_rng(9)
def J2(a): return np.array([[a[0,0]+a[1,1],a[1,2],-a[0,2]],[a[2,1],a[0,0]+a[2,2],a[0,1]],[-a[2,0],a[1,0],a[1,1]+a[2,2]]])
worst_eig=0; worst_formula=0; worst_neg=-np.inf
for _ in range(20000):
    Lh,bv,mu,r1,r2,Lv,bh,mv=np.exp(rng.uniform(-3,3,8)); N=Lh/mu; Nv=Lv/mv; m1=mu+r1; m2=mu+r2
    u=rng.dirichlet([1,1,1]); I,R=N*u[0],N*u[1]; Iv=Nv*rng.uniform(); S=N-I-R; Sv=Nv-Iv
    f=lambda x: np.array([bv*x[2]*(N-x[0]-x[1])-m1*x[0], r1*x[0]-m2*x[1], bh*(Nv-x[2])*x[0]-mv*x[2]])
    x=np.array([I,R,Iv]); a=np.array([[-bv*Iv-m1,-bv*Iv,bv*S],[r1,-m2,0],[bh*Sv,0,-bh*I-mv]])
    # finite-difference Jacobian check
    h=1e-7*np.maximum(x,1e-3); Jfd=np.stack([(f(x+h[j]*np.eye(3)[j])-f(x-h[j]*np.eye(3)[j]))/(2*h[j]) for j in range(3)],1)
    worst_eig=max(worst_eig,np.abs(Jfd-a).max()/(np.abs(a).max()))
    ev=np.linalg.eigvals(a); sums=np.sort_complex(np.array([ev[0]+ev[1],ev[0]+ev[2],ev[1]+ev[2]])); e2=np.sort_complex(np.linalg.eigvals(J2(a)))
    worst_eig=max(worst_eig,np.abs(sums-e2).max()/np.abs(ev).max())
    lo=r1/m2; hi=1+m1/(bv*Nv)
    if lo>=hi: continue
    k=np.sqrt(lo*hi) if lo>0 else hi/2
    p=np.array([1/I,k/Iv,1/Iv]); xd=f(x); dlogp=np.array([-xd[0]/I,-xd[2]/Iv,-xd[2]/Iv])
    B=np.diag(dlogp)+np.diag(p)@J2(a)@np.diag(1/p)
    mu_inf=max(B[i,i]+sum(abs(B[i,j]) for j in range(3) if j!=i) for i in range(3))
    rows=[-bv*Iv-m2, bv*Iv*(k-1)-m1-bh*I-bh*Sv*I/Iv, -m2-bh*I+r1/k]
    worst_formula=max(worst_formula,abs(mu_inf-max(rows))/(1+abs(mu_inf)))
    bound=max(-m2+r1/k, max(0,bv*Nv*(k-1))-m1)   # claimed uniform bound <0
    worst_neg=max(worst_neg,(mu_inf-bound)/(1+abs(bound)), )
    assert bound<0
print('Jacobian/compound check (rel err):',worst_eig); print('row formula vs matrix (rel err):',worst_formula); print('mu - bound (should be <=0):',worst_neg)
