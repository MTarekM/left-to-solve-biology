"""Global certificate at a fixed parameter point for family with Wq (shifted Volterra):
   Vdot<0 on the CLOSED feasible region {s,w>0; i,r,v>=0; N<=Nmax} minus E*, via log-coordinates allowing -inf."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, time
sys.path.insert(0,_os.path.join(_ROOT,'c4'))
from vregion import I, dn, up, inf
import cert4d
from cert4d import setup, vdot_upper_mv, hess_neg_boxes, ETAQ
def ex(lo,hi,k=1.0):
    with np.errstate(over='ignore',invalid='ignore'):
        a=np.exp(k*lo); b=np.exp(k*hi)
    a=np.nan_to_num(a,nan=0.0,posinf=inf); b=np.nan_to_num(b,nan=0.0,posinf=inf)
    return I(dn(dn(np.minimum(a,b))),up(up(np.maximum(a,b))))
def struct_upper(st,B,cd):
    eps,om,dd,sig=st['P']; rho=st['rho']; Ns=st['Ns']; r1=1-eps-dd; c1=float(cd['Vc'])
    sI,iI,rI,vI=ex(B[:,0],B[:,1]),ex(B[:,2],B[:,3]),ex(B[:,4],B[:,5]),ex(B[:,6],B[:,7])
    wI=I(np.maximum(dn(2-up(vI.b)),0.0),up(2-dn(vI.a)))
    # lower bounds of the positive singular groups
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        inv_s_lo=np.where(sI.b>0,dn(1/up(sI.b)),inf); inv_w_lo=np.where(wI.b>0,dn(1/up(wI.b)),inf)
        inv_s_hi=np.where(sI.a>0,up(1/dn(sI.a)),inf); inv_w_hi=np.where(wI.a>0,up(1/dn(wI.a)),inf)
        svi_lo=np.where(iI.b>0,dn(sI.a*vI.a/up(iI.b)),inf)
        wiv_lo=np.where(vI.b>0,dn(wI.a*iI.a/up(vI.b)),inf)
        amgm=np.maximum(dn(2*np.sqrt(np.maximum(dn(sI.a*wI.a),0.0))),0.0)
    ratio_lo=np.fmax(np.nan_to_num(svi_lo+wiv_lo,nan=0.0),amgm)
    # bracket_s = 1 + eps sig (s-1)^2 - om rho (s-1)(r-1) ; need lower bound
    br_s=1+eps*sig*(sI-1).sq()-om*rho*(sI-1)*(rI-1)
    br_w=1+(vI-1).sq()
    # -Vc_dot = [1/s]*br_s + [1/w]*br_w + (s v/i + w i/v) - 4  (+ nothing else)
    with np.errstate(invalid='ignore',over='ignore'):
        ps=np.where(br_s.a>=0,dn(inv_s_lo*br_s.a),dn(inv_s_hi*br_s.a))
        pw=np.where(br_w.a>=0,dn(inv_w_lo*br_w.a),dn(inv_w_hi*br_w.a))
    negVc_lo=ps+pw+ratio_lo-4
    negVc_lo=np.nan_to_num(negVc_lo,nan=-inf)
    N=sig*sI+iI+rho*rI; n=N/Ns; Lam=eps*Ns+dd
    ndot=(Lam-eps*N-dd*iI)/Ns; rdot=(r1/rho)*iI-(om+eps)*rI
    rest=I(np.zeros(len(B)))
    if 'Qnn' in cd: rest=rest+float(cd['Qnn'])*2*(n-1)*ndot
    if 'Qrr' in cd: rest=rest+float(cd['Qrr'])*2*(rI-1)*rdot
    if 'Qrn' in cd: rest=rest+float(cd['Qrn'])*((rI-1)*ndot+(n-1)*rdot)
    if 'Wq' in cd:
        qI=rI+ETAQ; rest=rest+float(cd['Wq'])*(1-(1+ETAQ)/qI)*rdot
    with np.errstate(invalid='ignore'):
        ub=up(rest.b-c1*negVc_lo)
    return np.nan_to_num(ub,nan=inf)
def certify_global(P,coef,names,L0=10.0,cap=80_000_000,verbose=True):
    st=setup(*P,coef,names); cd=dict(zip(names,coef)); t0=time.time()
    sig=P[3]; Nmax=float(st['Nmax'].b[0])*(1+1e-9); rho_lo=float(st['rho'].a[0])
    ub=[np.log(Nmax/sig),np.log(Nmax),np.log(Nmax/rho_lo),np.log(2.0)]
    stack=[np.array([[-inf,ub[0],-inf,ub[1],-inf,ub[2],-inf,ub[3]]])]; total=0; BATCH=200000
    while stack:
        Bx=stack.pop()
        if len(Bx)>BATCH: stack.append(Bx[BATCH:]); Bx=Bx[:BATCH]
        total+=len(Bx)
        if total>cap: return 'OPEN',Bx
        with np.errstate(over='ignore'):
            Nlo=sig*np.exp(Bx[:,0])+np.exp(Bx[:,2])+rho_lo*np.exp(Bx[:,4])
        feas=Nlo<=Nmax
        u1=struct_upper(st,Bx,cd)
        fin=np.all(np.isfinite(Bx),axis=1)&(Bx[:,7]<np.log(2.0)-1e-12)
        u2=np.full(len(Bx),inf)
        if fin.any():
            u2[fin]=vdot_upper_mv(st,Bx[fin])
        bad=feas&~(np.minimum(u1,u2)<0)
        U=np.minimum(u1,u2)
        near=bad&fin&np.all([(Bx[:,2*j]>=-0.7)&(Bx[:,2*j+1]<=0.5) for j in range(4)],axis=0)
        if near.any():
            ok=hess_neg_boxes(st,Bx[near]); idx=np.where(near)[0]; bad[idx[ok]]=False
        Bx=Bx[bad]
        if not len(Bx): continue
        lo=Bx[:,0::2].copy(); hi=Bx[:,1::2]
        wd=np.where(np.isinf(lo),np.where(hi>-L0,1e9,0.0),hi-lo)
        if np.min(np.max(wd,1))<1e-7:
            j=np.argmin(np.max(wd,1)); bb=Bx[j:j+1]
            print('DEBUG failing box u1 recomputed',struct_upper(st,bb,cd),' feas',feas.sum(),flush=True)
            return 'FAILED',Bx[j]
        k=wd.argmax(1); Lb=Bx.copy(); Rb=Bx.copy()
        for j in range(4):
            sel=k==j
            l=Bx[sel,2*j]; h=Bx[sel,2*j+1]
            m=np.where(np.isinf(l),np.minimum(h-3.0,-L0),(l+h)/2)
            Lb[sel,2*j+1]=m; Rb[sel,2*j]=m
        stack.append(np.vstack([Lb,Rb]))
        if verbose and (total//5_000_000)!=((total-len(Bx))//5_000_000): print('  processed',total,round(time.time()-t0,1),flush=True)
    return 'CERTIFIED',(total,time.time()-t0)
if __name__=='__main__':
    P=[float(x) for x in sys.argv[1:5]]; coef=np.load(sys.argv[5]); names=sys.argv[6].split(',')
    print(certify_global(P,coef,names))
