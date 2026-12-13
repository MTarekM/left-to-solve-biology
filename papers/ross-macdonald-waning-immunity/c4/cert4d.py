"""Rigorous 4-D certificate for family (b): V = c_Wr W(r) + c_Vc Vc + c_Qrr (r-1)^2 + c_Qrn (r-1)(n-1) + c_Qnn (n-1)^2.
Model normalised: S=sigma*s, I=i, R=rho*r, Iv=v, Sv=w=2-v ; parameters exact reals derived from float (eps,omega,d,sigma)."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, sympy as sp, time
sys.path.insert(0,_os.path.join(_ROOT,'c4'))
from vregion import I, dn, up, inf
E_,O_,D_,G_=sp.symbols('e o d g',positive=True)   # eps, omega, d, sigma
s,i,r,v,w,q=sp.symbols('s i r v w qq',positive=True)
ETAQ=0.05
PR,QN=sp.symbols('p q',positive=True)
r1=1-E_-D_; rho=PR; Ns=QN
# dynamics in physical units with Ss=g, Is=1, Rs=rho, Ivs=1, Svs=1, Nv=2 (see phys()):
Lh=E_*Ns+D_; bv=1/G_; mu=E_; r2=O_; de=D_; Lv=2; bh=1; mv=1
S,I_,R,Iv,Sv=G_*s,i,rho*r,v,w
dS=Lh-bv*Iv*S-mu*S+r2*R; dI=bv*Iv*S-(mu+de+r1)*I_; dR=r1*I_-(r2+mu)*R; dIv=bh*Sv*I_-mv*Iv; dSv=Lv-bh*Sv*I_-mv*Sv
ds,di,dr,dv,dw=dS/G_,dI,dR/rho,dIv,dSv
n=(S+I_+R)/Ns; dn_=(dS+dI+dR)/Ns
W=lambda x: x-1-sp.log(x)
Wd=lambda x,dx: (1-1/x)*dx
terms={'Wq':(1-(1+ETAQ)/q)*dr,'Wr':Wd(r,dr),'Vc':G_*Wd(s,ds)+Wd(i,di)+Wd(w,dw)+Wd(v,dv),'Qrr':2*(r-1)*dr,'Qrn':(r-1)*dn_+(n-1)*dr,'Qnn':2*(n-1)*dn_}
Vfun={'Wq':r-1-(1+ETAQ)*sp.log(q/(1+ETAQ)),'Wr':W(r),'Vc':G_*W(s)+W(i)+W(w)+W(v),'Qrr':(r-1)**2,'Qrn':(r-1)*(n-1),'Qnn':(n-1)**2}
def laurent(expr):
    expr=sp.expand(expr); out={}
    for t in sp.Add.make_args(expr):
        c,mon=t.as_independent(s,i,r,v,w,q,as_Add=False)
        pd=mon.as_powers_dict()
        pw=tuple(int(pd.get(x,0)) for x in (s,i,r,v,w,q))
        assert all(k in (s,i,r,v,w,q) for k in pd if k!=1), mon
        out[pw]=out.get(pw,0)+c
    return out
def ival(c,params):
    f=sp.lambdify((E_,O_,D_,G_),c,'math')
    # evaluate coefficient (rational function of params) with interval arithmetic through the I class
    g=sp.lambdify((E_,O_,D_,G_),c,modules=[{'Pow':None}])
    return g(*params)
class Pw:
    pass
def ipow(x,k):
    if k==0: return I(np.ones_like(x.a))
    if k<0: return 1/ipow(x,-k)
    y=x
    for _ in range(k-1): y=y*x
    return y
I.__pow__=lambda self,k: ipow(self,int(k))
def setup(eps,om,dd,sig,coef,names):
    Vd=sum(float(c)*terms[nm] for c,nm in zip(coef,names))
    # substitute w only as independent variable (w=2-v handled in box ranges)
    L=laurent(Vd)
    P=[I(np.array([x])) for x in (eps,om,dd,sig)]
    rhoI0=(1-P[0]-P[2])/(P[0]+P[1]); NsI0=P[3]+1+rhoI0
    coefs={}
    for pw,c in L.items():
        f=sp.lambdify((E_,O_,D_,G_,PR,QN),c,'numpy')
        val=f(*P,rhoI0,NsI0)
        if not isinstance(val,I): val=I(np.array([float(val)]))
        coefs[pw]=val
    # Hessian of Vdot in (s,i,r,v) with w=2-v
    Vdv=Vd.subs(w,2-v).subs(q,r+ETAQ); X=(s,i,r,v)
    H=[[sp.lambdify((s,i,r,v,E_,O_,D_,G_,PR,QN),sp.diff(Vdv,a,b),'numpy') for b in X] for a in X]
    Vf=sp.lambdify((s,i,r,v,w,q,E_,O_,D_,G_,PR,QN),sum(float(c)*Vfun[nm] for c,nm in zip(coef,names)),'numpy')
    rhoI=(1-P[0]-P[2])/(P[0]+P[1]); NsI=P[3]+1+rhoI; NmaxI=NsI+P[2]/P[0]   # Lh/mu in units of ... (N units)
    return dict(L=coefs,H=H,P=P,rho=rhoI,Ns=NsI,Nmax=NmaxI,Vf=Vf,nterms=len(L))
def qrange(B,k,cen=False):
    lo=(B[:,4]+B[:,5])/2 if cen else B[:,4]; hi=(B[:,4]+B[:,5])/2 if cen else B[:,5]
    ql=np.log(dn(np.exp(lo)+ETAQ)); qh=np.log(up(np.exp(hi)+ETAQ))
    return mono_range(ql-1e-15,qh+1e-15,k)
def mono_range(lo,hi,k):
    """range of exp(k*x) for x in [lo,hi] (vectors), outward"""
    a=np.exp(k*lo); b=np.exp(k*hi)
    return I(dn(dn(np.minimum(a,b))),up(up(np.maximum(a,b))))
def vdot_upper(st,B):
    """B: (n,8) log-box [ls0,ls1,li0,li1,lr0,lr1,lv0,lv1]. returns upper bound of Vdot."""
    vlo=np.exp(B[:,6]); vhi=np.exp(B[:,7]); wI=I(dn(2-up(vhi)),up(2-dn(vlo)))
    lw0=np.log(np.maximum(wI.a,1e-300)); lw1=np.log(wI.b)
    tot=I(np.zeros(len(B)))
    for pw,c in st['L'].items():
        t=c
        for j,k in enumerate(pw[:4]):
            if k: t=t*mono_range(B[:,2*j],B[:,2*j+1],k)
        if pw[4]: t=t*mono_range(lw0-1e-15,lw1+1e-15,pw[4])
        if pw[5]: t=t*qrange(B,pw[5])
        tot=tot+t
    return tot.b
def hess_ok(st,h):
    """interval Hessian of Vdot over box |z-1|<=h, Gershgorin negative definiteness."""
    box=[I(np.array([1-h]),np.array([1+h]))]*4
    P=st['P']+[st['rho'],st['Ns']]; M=[[st['H'][a][b](*box,*P) for b in range(4)] for a in range(4)]
    M=[[x if isinstance(x,I) else I(np.array([float(x)])) for x in row] for row in M]
    rows=[M[a][a].b+sum(np.maximum(np.abs(M[a][b].a),np.abs(M[a][b].b)) for b in range(4) if b!=a) for a in range(4)]
    return max(float(np.max(x)) for x in rows)
def vdot_upper_mv(st,B):
    """mean-value enclosure in log coordinates; returns min(naive, MV) upper bound"""
    n=len(B); cen=(B[:,0::2]+B[:,1::2])/2; rad=(B[:,1::2]-B[:,0::2])/2
    vlo=np.exp(B[:,6]); vhi=np.exp(B[:,7]); wI=I(dn(2-up(vhi)),up(2-dn(vlo)))
    lw0=np.log(np.maximum(wI.a,1e-300))-1e-15; lw1=np.log(wI.b)+1e-15
    vc=np.exp(cen[:,3]); wc=I(dn(2-up(vc)),up(2-dn(vc))); lwc0=np.log(np.maximum(wc.a,1e-300))-1e-15; lwc1=np.log(wc.b)+1e-15
    naive=I(np.zeros(n)); V0=I(np.zeros(n)); G=[I(np.zeros(n)) for _ in range(4)]
    def rng(pw,box=True):
        t=I(np.ones(n))
        for j,k in enumerate(pw[:4]):
            if k: t=t*(mono_range(B[:,2*j],B[:,2*j+1],k) if box else mono_range(cen[:,j],cen[:,j],k))
        if pw[4]: t=t*(mono_range(lw0,lw1,pw[4]) if box else mono_range(lwc0,lwc1,pw[4]))
        if len(pw)>5 and pw[5]: t=t*qrange(B,pw[5],cen=not box)
        return t
    for pw,c in st['L'].items():
        M=c*rng(pw); naive=naive+M; V0=V0+c*rng(pw,False)
        for j in range(3):
            if pw[j]: G[j]=G[j]+M*float(pw[j])
        # d/dzeta_v of v^a w^b = a v^a w^b - b v^(a+1) w^(b-1)
        if pw[3]: G[3]=G[3]+M*float(pw[3])
        if pw[4]: G[3]=G[3]-c*rng((pw[0],pw[1],pw[2],pw[3]+1,pw[4]-1,pw[5]))*float(pw[4])
        # d/dzeta_r of q^k = k q^(k-1) r
        if pw[5]: G[2]=G[2]+c*rng((pw[0],pw[1],pw[2]+1,pw[3],pw[4],pw[5]-1))*float(pw[5])
    mv=V0.b.copy()
    for j in range(4): mv=up(mv+up(np.maximum(np.abs(G[j].a),np.abs(G[j].b))*rad[:,j]))
    return np.minimum(naive.b,mv)
def vdot_upper_struct(st,B,coef,names):
    eps,om,dd,sig=[x for x in st['P']]; rho=st['rho']; Ns=st['Ns']; n_=len(B)
    def ex(j,k=1.0): return mono_range(B[:,2*j],B[:,2*j+1],k)
    sI,iI,rI,vI=ex(0),ex(1),ex(2),ex(3)
    vlo=np.exp(B[:,6]); vhi=np.exp(B[:,7]); wI=I(dn(2-up(vhi)),up(2-dn(vlo)))
    winv=I(dn(1/wI.b),up(1/np.maximum(wI.a,1e-300)))
    one=1.0
    r1=1-eps-dd
    # monotone pieces
    G=mono_range(B[:,0],B[:,1],-1)+ (sI*vI)/iI*0 + 0   # placeholder replaced below
    # s*v/i : increasing in s,v decreasing in i -> exact range from corners
    svi=I(dn(dn(np.exp(B[:,0]+B[:,6]-B[:,3]))),up(up(np.exp(B[:,1]+B[:,7]-B[:,2]))))
    wiv=wI*mono_range(B[:,2],B[:,3],1)*mono_range(B[:,6],B[:,7],-1)
    Gt=mono_range(B[:,0],B[:,1],-1)+svi+winv+wiv-4
    vm1=vI-1; t2=vm1.sq()*winv
    sm1os=1-mono_range(B[:,0],B[:,1],-1)          # (s-1)/s  increasing in s
    t3=eps*sig*(sI-1)*sm1os
    t4=om*rho*sm1os*(rI-1)
    negVc=Gt+t2+t3-t4
    N=sig*sI+iI+rho*rI; n=N/Ns
    Lam=eps*Ns+dd
    ndot=(Lam-eps*N-dd*iI)/Ns
    rdot=(r1/rho)*iI-(om+eps)*rI
    cd=dict(zip(names,coef))
    tot=-(float(cd['Vc'])*negVc)
    if 'Qnn' in cd: tot=tot+float(cd['Qnn'])*2*(n-1)*ndot
    if 'Qrr' in cd: tot=tot+float(cd['Qrr'])*2*(rI-1)*rdot
    if 'Qrn' in cd: tot=tot+float(cd['Qrn'])*((rI-1)*ndot+(n-1)*rdot)
    if 'Wr' in cd: tot=tot+float(cd['Wr'])*(1-mono_range(B[:,4],B[:,5],-1))*rdot
    if 'Wq' in cd: tot=tot+float(cd['Wq'])*(1-(1+ETAQ)*qrange(B,-1))*rdot
    return tot.b
def hess_neg_boxes(st,Bx):
    """for log-boxes Bx: is the interval Hessian of Vdot over hull(box U {E*}) negative definite (Weyl test)?"""
    zl=np.minimum(np.exp(Bx[:,0::2]),1.0); zh=np.maximum(np.exp(Bx[:,1::2]),1.0)
    zi=[I(dn(dn(zl[:,j])),up(up(zh[:,j]))) for j in range(4)]
    P=[I(np.full(len(Bx),x.a[0]),np.full(len(Bx),x.b[0])) for x in st['P']+[st['rho'],st['Ns']]]
    n=len(Bx); Hm=np.zeros((n,4,4)); Hr=np.zeros((n,4,4))
    for a in range(4):
        for b in range(4):
            x=st['H'][a][b](*zi,*P)
            if not isinstance(x,I): x=I(np.full(n,float(x)))
            Hm[:,a,b]=(x.a+x.b)/2; Hr[:,a,b]=(x.b-x.a)/2
    Hm=(Hm+Hm.transpose(0,2,1))/2; lam=np.linalg.eigvalsh(Hm)[:,-1]
    rad=np.sqrt((Hr**2).sum((1,2)))
    scale=np.abs(Hm).max((1,2))
    return lam+rad+1e-9*scale+1e-300<0
def certify(eps,om,dd,sig,coef,names,Lcut=20.0,h=0.02,cap=20_000_000,verbose=True):
    st=setup(eps,om,dd,sig,coef,names); t0=time.time()
    if verbose: print('terms',st['nterms'],flush=True)
    rho=float(st['rho'].b[0]); Nmax=float(st['Nmax'].b[0])*(1+1e-9)
    ub=[np.log(Nmax/sig),np.log(Nmax),np.log(Nmax/float(st['rho'].a[0])),np.log(2.0)]
    stack=[np.array([[-Lcut,ub[0],-Lcut,ub[1],-Lcut,ub[2],-Lcut,ub[3]]])]; total=0; BATCH=200000
    while stack:
        Bx=stack.pop()
        if len(Bx)>BATCH:
            stack.append(Bx[BATCH:]); Bx=Bx[:BATCH]
        total+=len(Bx)
        if total>cap: return 'OPEN',np.vstack([Bx]+stack[-50:])
        Nlo=sig*np.exp(Bx[:,0])+np.exp(Bx[:,2])+float(st['rho'].a[0])*np.exp(Bx[:,4])
        feas=(Nlo<=Nmax)&(np.exp(Bx[:,6])<2-np.exp(-Lcut))
        ub_=np.minimum(vdot_upper_mv(st,Bx),vdot_upper_struct(st,Bx,coef,names))
        bad=feas&~(ub_<0)
        near=bad&np.all([(Bx[:,2*j]>=-0.7)&(Bx[:,2*j+1]<=0.5) for j in range(4)],axis=0)
        if near.any():
            ok=hess_neg_boxes(st,Bx[near]); idx=np.where(near)[0]; bad[idx[ok]]=False
        Bx=Bx[bad]
        if not len(Bx): continue
        wd=Bx[:,1::2]-Bx[:,0::2]
        if wd.max(1).min()<1e-7: return 'FAILED',Bx[wd.max(1).argmin()]
        k=wd.argmax(1); Lb=Bx.copy(); Rb=Bx.copy()
        for j in range(4):
            sel=k==j; m=(Bx[sel,2*j]+Bx[sel,2*j+1])/2; Lb[sel,2*j+1]=m; Rb[sel,2*j]=m
        stack.append(np.vstack([Lb,Rb]))
        if verbose and (total//5_000_000)!=((total-len(Bx))//5_000_000): print('  processed',total,'stack chunks',len(stack),round(time.time()-t0,1),flush=True)
    return 'CERTIFIED',(total,time.time()-t0)
if __name__=='__main__':
    coef=np.load('coef_b1.npy'); names=open('names_b1.txt').read().split(',')
    print(certify(1.3662e-04,4.9885,0.18675,1.9140,coef,names,Lcut=float(sys.argv[1]) if len(sys.argv)>1 else 8.0))
