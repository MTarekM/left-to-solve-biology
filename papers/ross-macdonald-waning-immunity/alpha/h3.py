import numpy as np
def hmin(E,O,S,al,N=4000):
    """min over u of the alpha>0 one-dimensional condition (float), scaled by u/p^2"""
    rho=(1-E)/(O+E); n=S+1+rho; wr=O*rho; Q=O*(1+O)*(1-E)/((O+E)**2*n)
    c1=(1-E)*(1+rho); c2=(1-E)*S
    Tm=(n/S)**(1/3); t=np.linspace(1e-4,Tm*(1-1e-7),N); u=t**3; p=u-1; ap=np.abs(p)
    ss=t*t+t+1; base=(3*t*t+2*t+1)/ss**2+E*S; w=1-S*u/n; Y=n*w/rho
    with np.errstate(all='ignore'):
        # u<1, q<0
        Qt=Q+al*c1; b=wr*w/u-al*c2; bp=b*ap
        M1=np.where(b<=0,0,np.where(bp<=2*Qt,b*b/(4*Qt),(bp-Qt)/ap**2))
        M2=np.minimum(np.maximum(al*c2-wr*w/u,0)**2/(4*(Q+al*c1)), al*c1*(np.sqrt(1+c2*ap/c1)-1)**2/ap**2)
        # u>=1
        A3=Q+al*c1/Y; b3=wr*w/u-al*c2/Y; M3=np.maximum(b3,0)**2/(4*A3)
        D=n*w/(1+rho); A4=Q+al*c1/D; b4=al*c2/D-wr*w/u; k=np.minimum(c2*ap/c1,1); M4=np.minimum(np.maximum(b4,0)**2/(4*A4), al*c1*(1-np.sqrt(1-k))**2/ap**2)
    M=np.where(u<1,np.maximum(M1,M2),np.maximum(M3,M4))
    return (base-u*M).min()
def best(E,O,S,grid=np.concatenate([[0],np.geomspace(1e-3,30,40)])):
    v=[hmin(E,O,S,a,800) for a in grid]; i=int(np.argmax(v)); return v[i],grid[i]
if __name__=='__main__':
    for E,O,S in [(2e-5,.31,.18),(0.01,5,.1),(0.3,1,1),(0.05,.2,.2)]:
        print(E,O,S,'a0',hmin(E,O,S,0),'best',best(E,O,S))
    rng=np.random.default_rng(1)
    for lo,hi,R in [(0.05,0.3,2.3),(0.0,0.05,2.3),(0,1,4.6)]:
        ok0=ok=0;K=300
        for _ in range(K):
            E=rng.uniform(lo,hi);O=np.exp(rng.uniform(-R,R));S=np.exp(rng.uniform(-R,R))
            ok0+=hmin(E,O,S,0,800)>=0; ok+=best(E,O,S)[0]>=0
        print(f'eps[{lo},{hi}] R={R}: alpha=0 {ok0/K:.2f}  best alpha {ok/K:.2f}')
