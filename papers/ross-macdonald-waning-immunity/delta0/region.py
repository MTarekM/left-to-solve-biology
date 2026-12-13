import sys, mpmath, time
from mpmath import iv
iv.dps=25
def h_lower(E,LO,LS,T):
    """rigorous lower bound of H/p^2 on a box: E=eps, LO=log omega, LS=log sigma, T=t (u=t^3); all iv intervals"""
    O=iv.exp(LO); S=iv.exp(LS); rho=(1-E)/(O+E); n=S+1+rho; wr=O*rho; Q=O*(1+O)*rho**2/((1-E)*n)
    u=T**3; ss=T*T+T+1
    g_p2=(3*T*T+2*T+1)/(T**3*ss**2)                 # g/p^2 exactly
    w=1-S*u/n
    M1=wr**2*w**2/(4*Q*u**2)                         # (B^2/4Q)/p^2
    if T.b<=1:                                       # u<=1: exact max over q in [-1,0]
        p=1-u; B=wr*w*p/u
        if (B-2*Q).b<=0: M=M1
        else:
            M2=(B-Q)/(p*p) if p.a>0 else iv.mpf([-mpmath.inf,mpmath.inf])
            M=iv.mpf([min(M1.a,M2.a),max(M1.b,M2.b)]) if (B-2*Q).a<0 else M2
    else: M=M1                                        # u>=1: unclipped bound (conservative)
    return (g_p2+E*S/u-M).a
def run(Ea,Eb,Oa,Ob,Sa,Sb,maxbox=3_000_000):
    LOa,LOb,LSa,LSb=mpmath.log(Oa),mpmath.log(Ob),mpmath.log(Sa),mpmath.log(Sb)
    # t range: (0, Tmax], Tmax = max over box of (n/sigma)^(1/3) ; n/sig = 1+(1+rho)/sig <= 1 + (1+(1-Ea)/(Oa+Ea))/Sa
    Tmax=float((1+(1+(1-Ea)/(Oa+Ea))/Sa)**(1/3.))*1.000001
    # t in (0,1]: the region near t=0 handled separately (g ~ 1/t^3 dominates); start at t0>0 and certify [0,t0] analytically
    t0=1e-3
    stack=[(Ea,Eb,float(LOa),float(LOb),float(LSa),float(LSb),t0,1.0),(Ea,Eb,float(LOa),float(LOb),float(LSa),float(LSb),1.0,Tmax)]
    nb=0; t1=time.time()
    while stack:
        e0,e1,o0,o1,s0,s1,a,b=stack.pop(); nb+=1
        if nb>maxbox: return 'UNDECIDED',nb,(e0,e1,o0,o1,s0,s1,a,b)
        lb=h_lower(iv.mpf([e0,e1]),iv.mpf([o0,o1]),iv.mpf([s0,s1]),iv.mpf([a,b]))
        if lb>=0: continue
        # split the widest (relative) dimension
        wd=[(e1-e0)/(Eb-Ea),(o1-o0)/(float(LOb-LOa)+1e-300),(s1-s0)/(float(LSb-LSa)+1e-300),(b-a)/Tmax]
        k=max(range(4),key=lambda i:wd[i])
        if max(wd)<1e-7: return 'FAILED',nb,(e0,e1,o0,o1,s0,s1,a,b,str(lb))
        if k==0: m=(e0+e1)/2; stack+=[(e0,m,o0,o1,s0,s1,a,b),(m,e1,o0,o1,s0,s1,a,b)]
        elif k==1: m=(o0+o1)/2; stack+=[(e0,e1,o0,m,s0,s1,a,b),(e0,e1,m,o1,s0,s1,a,b)]
        elif k==2: m=(s0+s1)/2; stack+=[(e0,e1,o0,o1,s0,m,a,b),(e0,e1,o0,o1,m,s1,a,b)]
        else: m=(a+b)/2; stack+=[(e0,e1,o0,o1,s0,s1,a,m),(e0,e1,o0,o1,s0,s1,m,b)]
    return 'CERTIFIED',nb,time.time()-t1
if __name__=='__main__':
    a=[float(x) for x in sys.argv[1:7]]; print(run(*a))
