import numpy as np, itertools, sys
from scipy.optimize import differential_evolution
PAIRS=list(itertools.combinations(range(4),2))
def compound2(a):
    """second additive compound of 4x4 (works on stacked arrays a[4,4,...])"""
    sh=a.shape[2:]; C=np.zeros((6,6)+sh)
    for c,(k,l) in enumerate(PAIRS):
        # image of e_k^e_l : sum_i a_ik e_i^e_l + sum_j a_jl e_k^e_j
        for i in range(4):
            for (x,y,coef) in [(i,l,a[i,k]),(k,i,a[i,l])]:
                if x==y: continue
                s=1
                if x>y: x,y=y,x; s=-1
                C[PAIRS.index((x,y)),c]+=s*coef
    return C
def model(par,X):
    Lh,bv,mu,r1,r2,Lv,bh,mv,de=par; Nv=Lv/mv; I,R,Iv,N=X; S=N-I-R; Sv=Nv-Iv; a=mu+de+r1; m2=mu+r2
    f=np.stack([bv*Iv*S-a*I, r1*I-m2*R, bh*Sv*I-mv*Iv, Lh-mu*N-de*I])
    Z=np.zeros_like(I)
    J=np.array([[-bv*Iv-a,-bv*Iv,bv*S,bv*Iv],[r1+Z,-m2+Z,Z,Z],[bh*Sv,Z,-bh*I-mv,Z],[-de+Z,Z,Z,-mu+Z]])
    return f,J
if __name__=='__main__':
    # self-test: eigenvalues of compound = pairwise sums
    rng=np.random.default_rng(0); a=rng.normal(size=(4,4)); ev=np.linalg.eigvals(a)
    s=np.sort_complex(np.array([ev[i]+ev[j] for i,j in PAIRS])); e2=np.sort_complex(np.linalg.eigvals(compound2(a)))
    print('compound check',np.abs(s-e2).max())
    C=compound2(np.array([[f'a{i}{j}' for j in range(4)] for i in range(4)],dtype=object)) if False else None
