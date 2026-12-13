"""Global certificate over a PARAMETER BOX: Vdot<0 on closed feasible region minus E*, for every (eps,om,d,sig) in the box."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, time
sys.path.insert(0,_os.path.join(_ROOT,'c4'))
from vregion import I, dn, up, inf
import cert4d
import gmv
from cert4d import setup, ETAQ
from global4d import ex
def iv(lo,hi): return I(np.array([dn(lo)]),np.array([up(hi)]))
class PB(tuple):
    pass
def make_pi(e0,e1,o0,o1,d0,d1,s0,s1):
    p=PB((iv(e0,e1),iv(o0,o1),iv(d0,d1),iv(s0,s1)))
    p.rho=iv((1-e1-d1)/(e1+o1)*(1-1e-15),(1-e0-d0)/(e0+o0)*(1+1e-15))
    p.omr=iv((1-e1-d1)/(1+e1/o0)*(1-1e-15),(1-e0-d0)/(1+e0/o1)*(1+1e-15))
    p.box=(e0,e1,o0,o1,d0,d1,s0,s1); return p
def struct_upper_p(Pi,B,cd):
    eps,om,dd,sig=Pi; rho=Pi.rho; OMR=Pi.omr; EPO=eps+om; Ns=sig+1+rho; r1=1-eps-dd; c1=float(cd['Vc'])
    sI,iI,rI,vI=ex(B[:,0],B[:,1]),ex(B[:,2],B[:,3]),ex(B[:,4],B[:,5]),ex(B[:,6],B[:,7])
    wI=I(np.maximum(dn(2-up(vI.b)),0.0),up(2-dn(vI.a)))
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        inv_s_lo=np.where(sI.b>0,dn(1/up(sI.b)),inf); inv_w_lo=np.where(wI.b>0,dn(1/up(wI.b)),inf)
        inv_s_hi=np.where(sI.a>0,up(1/dn(sI.a)),inf); inv_w_hi=np.where(wI.a>0,up(1/dn(wI.a)),inf)
        svi_lo=np.where(iI.b>0,dn(sI.a*vI.a/up(iI.b)),inf); wiv_lo=np.where(vI.b>0,dn(wI.a*iI.a/up(vI.b)),inf)
        amgm=np.maximum(dn(2*np.sqrt(np.maximum(dn(sI.a*wI.a),0.0))),0.0)
    ratio_lo=np.fmax(np.nan_to_num(svi_lo+wiv_lo,nan=0.0),amgm)
    br_s=1+eps*sig*(sI-1).sq()-OMR*(sI-1)*(rI-1); br_w=1+(vI-1).sq()
    with np.errstate(invalid='ignore',over='ignore'):
        ps=np.where(br_s.a>=0,dn(inv_s_lo*br_s.a),dn(inv_s_hi*br_s.a))
        pw=np.where(br_w.a>=0,dn(inv_w_lo*br_w.a),dn(inv_w_hi*br_w.a))
    negVc_lo=np.nan_to_num(ps+pw+ratio_lo-4,nan=-inf)
    N=sig*sI+iI+rho*rI; n=N/Ns; Lam=eps*Ns+dd
    ndot=(Lam-eps*N-dd*iI)/Ns; rdot=EPO*(iI-rI)
    rest=I(np.zeros(len(B)))
    if 'Qnn' in cd: rest=rest+float(cd['Qnn'])*2*(n-1)*ndot
    if 'Qrr' in cd: rest=rest+float(cd['Qrr'])*2*(rI-1)*rdot
    if 'Qrn' in cd: rest=rest+float(cd['Qrn'])*((rI-1)*ndot+(n-1)*rdot)
    if 'Wq' in cd and float(cd['Wq'])!=0: rest=rest+float(cd['Wq'])*(1-(1+ETAQ)/(rI+ETAQ))*rdot
    with np.errstate(invalid='ignore'): ub=up(rest.b-c1*negVc_lo)
    return np.nan_to_num(ub,nan=inf)
def hess_neg_p(st,Pi,Bx):
    zl=np.minimum(np.exp(Bx[:,0::2]),1.0); zh=np.maximum(np.exp(Bx[:,1::2]),1.0)
    zi=[I(dn(dn(zl[:,j])),up(up(zh[:,j]))) for j in range(4)]
    n=len(Bx); eps,om,dd,sig=Pi; rho=Pi.rho; Ns=sig+1+rho
    Pn=[I(np.full(n,x.a[0]),np.full(n,x.b[0])) for x in (eps,om,dd,sig,rho,Ns)]
    Hm=np.zeros((n,4,4)); Hr=np.zeros((n,4,4))
    for a in range(4):
        for b in range(4):
            x=st['H'][a][b](*zi,*Pn)
            if not isinstance(x,I): x=I(np.full(n,float(x)))
            Hm[:,a,b]=(x.a+x.b)/2; Hr[:,a,b]=(x.b-x.a)/2
    Hm=(Hm+Hm.transpose(0,2,1))/2; lam=np.linalg.eigvalsh(Hm)[:,-1]; rad=np.sqrt((Hr**2).sum((1,2)))
    return lam+rad+1e-9*np.abs(Hm).max((1,2))<0
def near_ok(st,Pi,Bx,depth=0,maxdepth=4):
    ok=hess_neg_p(st,Pi,Bx)
    if ok.all() or depth>=maxdepth: return ok
    e0,e1,o0,o1,d0,d1,s0,s1=Pi.box
    rel=[(e1-e0)/e1,(o1-o0)/o1,(d1-d0)/d1,(s1-s0)/s1]; k=int(np.argmax(rel))
    b=list(Pi.box); m=(b[2*k]+b[2*k+1])/2
    b1=b.copy(); b1[2*k+1]=m; b2=b.copy(); b2[2*k]=m
    sub=~ok; res=ok.copy()
    r1=near_ok(st,make_pi(*b1),Bx[sub],depth+1,maxdepth); r2=near_ok(st,make_pi(*b2),Bx[sub],depth+1,maxdepth)
    res[np.where(sub)[0]]=r1&r2; return res
def gbox_near(st,Pi,Bb): return bool(near_ok(st,Pi,Bb,maxdepth=6)[0])
def certify_pbox(pbox,coef,names,L0=10.0,cap=150_000_000,verbose=False):
    """pbox=[e0,e1,o0,o1,d0,d1,s0,s1] (linear)."""
    e0,e1,o0,o1,d0,d1,s0,s1=pbox
    st=setup((e0+e1)/2,(o0+o1)/2,(d0+d1)/2,(s0+s1)/2,coef,names)   # only Hessian lambdas reused (param-generic)
    Pi=make_pi(e0,e1,o0,o1,d0,d1,s0,s1); cd=dict(zip(names,coef)); t0=time.time(); T=gmv.build(coef,names)
    # certify a ball around E* once (Hessian over the ball, for the whole parameter box)
    hb=None
    for h in (0.05,0.03,0.02,0.01,0.005,0.002):
        Bb=np.array([[np.log(1-h),np.log(1+h)]*4])
        if gbox_near(st,Pi,Bb): hb=h; break
    if hb is None: return 'BALL FAIL',None
    lb_,ub_=np.log(1-hb),np.log(1+hb)
    if verbose: print('   E*-ball certified with h=',hb,flush=True)
    rho_lo=(1-e1-d1)/(e1+o1); rho_hi=(1-e0-d0)/(e0+o0); Nmax_hi=(s1+1+rho_hi+d1/e0)*(1+1e-9)
    ub=[np.log(Nmax_hi/s0),np.log(Nmax_hi),np.log(Nmax_hi/rho_lo),np.log(2.0)]
    stack=[np.array([[-inf,ub[0],-inf,ub[1],-inf,ub[2],-inf,ub[3]]])]; total=0; BATCH=200000
    while stack:
        Bx=stack.pop(); tb=time.time()
        if len(Bx)>BATCH: stack.append(Bx[BATCH:]); Bx=Bx[:BATCH]
        total+=len(Bx)
        if total>cap: return 'OPEN',Bx
        with np.errstate(over='ignore'):
            Nlo=s0*np.exp(Bx[:,0])+np.exp(Bx[:,2])+rho_lo*np.exp(Bx[:,4])
        feas=Nlo<=Nmax_hi
        u=struct_upper_p(Pi,Bx,cd)
        fin=np.all(np.isfinite(Bx),axis=1)&(Bx[:,7]<np.log(2.0)-1e-12)
        if fin.any():
            u2=np.full(len(Bx),inf); u2[fin]=gmv.vdot_upper_mvp(T,Bx[fin],Pi.box); u=np.minimum(u,u2)
        bad=feas&~(u<0)
        near=bad&fin&np.all([(Bx[:,2*j]>=lb_)&(Bx[:,2*j+1]<=ub_) for j in range(4)],axis=0)
        bad[near]=False
        if verbose and time.time()-tb>20: print('   slow batch',len(Bx),'near',int(near.sum()),round(time.time()-tb,1),flush=True)
        Bx=Bx[bad]
        if not len(Bx): continue
        lo=Bx[:,0::2]; hi=Bx[:,1::2]
        wd=np.where(np.isinf(lo),np.where(hi>-L0,1e9,0.0),hi-lo)
        if np.min(np.max(wd,1))<1e-7: return 'FAILED',Bx[np.argmin(np.max(wd,1))]
        k=wd.argmax(1); Lb=Bx.copy(); Rb=Bx.copy()
        for j in range(4):
            sel=k==j; l=Bx[sel,2*j]; h=Bx[sel,2*j+1]
            m=np.where(np.isinf(l),np.minimum(h-3.0,-L0),(l+h)/2); Lb[sel,2*j+1]=m; Rb[sel,2*j]=m
        stack.append(np.vstack([Lb,Rb]))
        if verbose and (total//2_000_000)!=((total-len(Bx))//2_000_000):
            nb=sum(len(x) for x in stack); print(f'   processed {total}  pending {nb}  t={time.time()-t0:.0f}s  last bad {len(Bx)} near {int(near.sum())}',flush=True)
    return 'CERTIFIED',(total,time.time()-t0)
if __name__=='__main__':
    c=np.load('coef_MALk_L10.npy'); names='Wq,Vc,Qrr,Qrn,Qnn'.split(',')
    p=[0.0013281976358082085,0.0796918581484925,0.029087528224199764,0.2143588864223069]
    for rel in [0.01,0.05]:
        box=sum([[x*(1-rel),x*(1+rel)] for x in p],[])
        t=time.time(); res,B=certify_pbox(box,c,names); print('rel',rel,res,(B if res=='CERTIFIED' else (np.round(B,4) if res=='FAILED' else len(B))),round(time.time()-t,1),flush=True)
