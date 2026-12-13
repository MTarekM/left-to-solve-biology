"""8-D mean-value enclosure (state + parameters) for the Laurent form of Vdot."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, sympy as sp
sys.path.insert(0,_os.path.join(_ROOT,'c4'))
from vregion import I, dn, up, inf
import cert4d
from cert4d import terms, E_,O_,D_,G_,PR,QN, s,i,r,v,w,q, ETAQ, laurent, mono_range, qrange
PARS=(E_,O_,D_,G_)
def build(coef,names):
    Vd=sum(float(c)*terms[nm] for c,nm in zip(coef,names))
    L=laurent(Vd); out=[]
    rho_e=(1-E_-D_)/(E_+O_); Ns_e=G_+1+rho_e
    for pw,c in L.items():
        ce=sp.sympify(c).subs(QN,Ns_e).subs(PR,rho_e)
        f=sp.lambdify(PARS,ce,'numpy'); df=[sp.lambdify(PARS,sp.diff(ce,x),'numpy') for x in PARS]
        out.append((pw,f,df))
    return out
def _I(x,n):
    if isinstance(x,I): return x
    return I(np.full(n,float(x)))
def vdot_upper_mvp(T,B,pbox):
    """B (n,8) finite log-box in state; pbox (e0,e1,o0,o1,d0,d1,s0,s1). Returns upper bound valid for all params in pbox."""
    n=len(B); e0,e1,o0,o1,d0,d1,s0,s1=pbox
    Pbox=[I(np.full(n,dn(a)),np.full(n,up(b))) for a,b in ((e0,e1),(o0,o1),(d0,d1),(s0,s1))]
    pc=[(e0+e1)/2,(o0+o1)/2,(d0+d1)/2,(s0+s1)/2]; Pc=[I(np.full(n,x)) for x in pc]
    radp=[up(max(b-c,c-a)) for (a,b),c in zip(((e0,e1),(o0,o1),(d0,d1),(s0,s1)),pc)]
    cen=(B[:,0::2]+B[:,1::2])/2; rad=(B[:,1::2]-B[:,0::2])/2
    vlo=np.exp(B[:,6]); vhi=np.exp(B[:,7]); wI=I(dn(2-up(vhi)),up(2-dn(vlo)))
    lw0=np.log(np.maximum(wI.a,1e-300))-1e-15; lw1=np.log(wI.b)+1e-15
    vc=np.exp(cen[:,3]); wc=I(dn(2-up(vc)),up(2-dn(vc))); lwc0=np.log(np.maximum(wc.a,1e-300))-1e-15; lwc1=np.log(wc.b)+1e-15
    def rng(pw,box=True):
        t=I(np.ones(n))
        for j,k in enumerate(pw[:4]):
            if k: t=t*(mono_range(B[:,2*j],B[:,2*j+1],k) if box else mono_range(cen[:,j],cen[:,j],k))
        if pw[4]: t=t*(mono_range(lw0,lw1,pw[4]) if box else mono_range(lwc0,lwc1,pw[4]))
        if pw[5]: t=t*qrange(B,pw[5],cen=not box)
        return t
    V0=I(np.zeros(n)); G=[I(np.zeros(n)) for _ in range(4)]; GP=[I(np.zeros(n)) for _ in range(4)]
    GPc=[I(np.zeros(n)) for _ in range(4)]; GPg=[[I(np.zeros(n)) for _ in range(4)] for _ in range(4)]
    for pw,f,df in T:
        cB=_I(f(*Pbox),n); cC=_I(f(*Pc),n); M=rng(pw); M0=rng(pw,False)
        V0=V0+cC*M0
        for j in range(3):
            if pw[j]: G[j]=G[j]+cC*M*float(pw[j])
        if pw[3]: G[3]=G[3]+cC*M*float(pw[3])
        if pw[4]: G[3]=G[3]-cC*rng((pw[0],pw[1],pw[2],pw[3]+1,pw[4]-1,pw[5]))*float(pw[4])
        if pw[5]: G[2]=G[2]+cC*rng((pw[0],pw[1],pw[2]+1,pw[3],pw[4],pw[5]-1))*float(pw[5])
        for k in range(4):
            dk=_I(df[k](*Pbox),n); GP[k]=GP[k]+dk*M; GPc[k]=GPc[k]+dk*M0
            for j in range(3):
                if pw[j]: GPg[k][j]=GPg[k][j]+dk*M*float(pw[j])
            if pw[3]: GPg[k][3]=GPg[k][3]+dk*M*float(pw[3])
            if pw[4]: GPg[k][3]=GPg[k][3]-dk*rng((pw[0],pw[1],pw[2],pw[3]+1,pw[4]-1,pw[5]))*float(pw[4])
            if pw[5]: GPg[k][2]=GPg[k][2]+dk*rng((pw[0],pw[1],pw[2]+1,pw[3],pw[4],pw[5]-1))*float(pw[5])
    ub=V0.b.copy()
    for j in range(4):
        gj=np.maximum(np.abs(G[j].a),np.abs(G[j].b))          # grad_z at central params over state box
        for k in range(4): gj=up(gj+up(np.maximum(np.abs(GPg[k][j].a),np.abs(GPg[k][j].b))*radp[k]))   # + d/dp grad_z * dp
        ub=up(ub+up(gj*rad[:,j]))
    for k in range(4):
        b1=np.maximum(np.abs(GP[k].a),np.abs(GP[k].b))
        b2=np.maximum(np.abs(GPc[k].a),np.abs(GPc[k].b))
        for j in range(4): b2=up(b2+up(np.maximum(np.abs(GPg[k][j].a),np.abs(GPg[k][j].b))*rad[:,j]))
        ub=up(ub+up(np.minimum(b1,b2)*radp[k]))
    return ub
