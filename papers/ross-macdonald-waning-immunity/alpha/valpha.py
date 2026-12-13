import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0,_os.path.join(_ROOT,'alpha'))
import numpy as np, time, json
from vregion import I, dn, up, cube, inf
from h3 import best
def isqrt(x): return I(dn(np.sqrt(np.maximum(x.a,0))),up(np.sqrt(np.maximum(x.b,0))))
def safe_div_ub(num_b,den_a):
    with np.errstate(all='ignore'):
        return np.where(den_a>0,up(up(num_b/np.where(den_a>0,den_a,1))),inf)
def hlow_a(E,O,S,T,al):
    rho=(1-E)/(O+E); n=S+1+rho; wr=O*rho; Q=O*(1+O)*(1-E)/((O+E).sq()*n)
    c1=(1-E)*(1+rho); c2=(1-E)*S
    u=cube(T); ss=T.sq()+T+1; p=1-u; ap=I(np.abs(np.where(T.b<=1,p.a,-p.b)),np.abs(np.where(T.b<=1,p.b,-p.a)))
    ap=I(np.where((p.a<0)&(p.b>0),0.0,ap.a),np.maximum(np.abs(p.a),np.abs(p.b)))
    ug=(3*T.sq()+2*T+1)/ss.sq(); w=1-S*u/n
    low=T.b<=1; high=T.a>=1
    # ---- u<1, q<0   (closed forms to limit interval dependency)
    Cq=O*(1-E)*n/(4*(1+O))                         # wr^2/(4Q)
    R1=al*S*(O+E)/O                                 # ub = wr*w - R1*wr*u... ub = wr*(w - R1*u)
    wu=w-R1*u                                       # ub/wr
    K1=1/(1/Cq+4*al*(1+O)*(O+E)/(O.sq()*(1-E)))     # wr^2/(4Qt)
    Qt=Q+al*c1; ub=wr*wu; d=ub*ap-2*Qt*u
    b1=safe_div_ub((K1*wu.sq()).b,u.a)              # ub^2/(4 Qt u)
    b2=safe_div_ub(up(ub.b*ap.b-dn(Qt.a*u.a)),ap.sq().a)
    uM1=np.where(wu.b<=0,0.0,np.where(d.b<=0,b1,np.where(d.a>0,b2,np.maximum(b1,b2))))
    # ---- u<1, q>0 : u*al*c2^2/(c1(sqrt(1+k)+1)^2), zero if al*c2*u <= wr*w
    k2=c2*ap/c1; uM2=(u*al*c2.sq()/(c1*(isqrt(1+k2)+1).sq())).b
    uM2=np.where((al*c2*u-wr*w).b<=0,0.0,uM2)
    # ---- u>=1, q>=0
    sg=(wr*n*w.sq()-al*c2*rho*u)
    with np.errstate(all='ignore'):
        okw=w.a>0
        Wpos=I(np.where(okw,w.a,1.0),np.where(okw,w.b,1.0))
        okw=okw&(u.a>0); Wpos=I(np.where(okw,w.a,1.0),np.where(okw,w.b,1.0)); Us=I(np.where(okw,u.a,1.0),np.where(okw,u.b,1.0))
        r3=al*(1-E)*S*Us/(O*n*Wpos.sq()); one=1-r3; uM3=(Cq*Wpos.sq()*one.sq()/Us).b
    wp=I(np.maximum(w.a,0.0),np.maximum(w.b,0.0)); Uq=I(np.where(u.a>0,u.a,1.0),np.where(u.a>0,u.b,1.0))
    uM3a=(Cq*wp.sq()/Uq).b                         # alpha-free bound (valid since A3>=Q and the alpha part of b3 only reduces b3>0)
    uM3=np.where(sg.b<=0,0.0,np.where(okw,np.minimum(uM3,uM3a),uM3a))
    # ---- u>=1, q<0 : u*al*c2^2/(c1(1+sqrt(1-k))^2)
    k4=c2*ap/c1; uM4=(u*al*c2.sq()/(c1*(isqrt(1-k4)+1).sq())).b
    Mlow=np.maximum(uM1,uM2); Mhigh=np.maximum(uM3,uM4)
    Mub=np.where(low,Mlow,np.where(high,Mhigh,np.maximum(Mlow,Mhigh)))
    return dn((ug+E*S).a-Mub)
def run(Ea,Eb,Oa,Ob,Sa,Sb,al,cap=200000):
    Tmax=up((1+(1+(1-Ea)/(Oa+Ea))/Sa)**(1/3.)*1.000001)
    B=np.array([[Ea,Eb,np.log(Oa),np.log(Ob),np.log(Sa),np.log(Sb),0.0,1.0],[Ea,Eb,np.log(Oa),np.log(Ob),np.log(Sa),np.log(Sb),1.0,Tmax]])
    spans=np.array([Eb-Ea,np.log(Ob/Oa),np.log(Sb/Sa),Tmax]); spans=np.where(spans>0,spans,np.inf); total=0
    while len(B):
        total+=len(B)
        if len(B)>cap or total>8*cap: return 'OPEN',total
        Oi=I(dn(dn(dn(dn(np.exp(B[:,2]))))),up(up(up(up(np.exp(B[:,3]))))))
        Si=I(dn(dn(dn(dn(np.exp(B[:,4]))))),up(up(up(up(np.exp(B[:,5]))))))
        lb=hlow_a(I(B[:,0],B[:,1]),Oi,Si,I(B[:,6],B[:,7]),al)
        B=B[~(lb>=0)]
        if not len(B): break
        wd=np.stack([(B[:,1]-B[:,0])/spans[0],(B[:,3]-B[:,2])/spans[1],(B[:,5]-B[:,4])/spans[2],(B[:,7]-B[:,6])/spans[3]],1)
        k=wd.argmax(1); L=B.copy(); R=B.copy()
        for j in range(4):
            sel=k==j; m=(B[sel,2*j]+B[sel,2*j+1])/2; L[sel,2*j+1]=m; R[sel,2*j]=m
        B=np.vstack([L,R])
    return 'CERTIFIED',total
def go(le0,le1,R,D,cap,tag):
    out={'cert':[],'fail':[],'open':[]}; tt=time.time(); st=[(le0,le1,-R,R,-R,R,0)]
    while st:
        b=st.pop(); a0,a1,o0,o1,s0,s1,d=b
        v,al=best(10**((a0+a1)/2),np.exp((o0+o1)/2),np.exp((s0+s1)/2))
        if v<0 and d>=D-3: out['fail'].append(b); continue
        r=('OPEN',0)
        if v>=0:
            r=run(10**a0,10**a1,np.exp(o0),np.exp(o1),np.exp(s0),np.exp(s1),0.0,cap//4)
            if r[0]!='CERTIFIED' and al>0: r=run(10**a0,10**a1,np.exp(o0),np.exp(o1),np.exp(s0),np.exp(s1),al,cap)
            else: al=0.0
        if r[0]=='CERTIFIED': out['cert'].append(b+(al,)); continue
        if d>=D: out['open'].append(b); continue
        w=[(a1-a0)/(le1-le0),(o1-o0)/(2*R),(s1-s0)/(2*R)]; k=int(np.argmax(w)); lo=[a0,o0,s0]; hi=[a1,o1,s1]; m=(lo[k]+hi[k])/2
        h1=hi.copy(); h1[k]=m; l2=lo.copy(); l2[k]=m
        st+=[(lo[0],h1[0],lo[1],h1[1],lo[2],h1[2],d+1),(l2[0],hi[0],l2[1],hi[1],l2[2],hi[2],d+1)]
    vol=lambda L:sum((b[1]-b[0])*(b[3]-b[2])*(b[5]-b[4]) for b in L)/((le1-le0)*4*R*R)
    print(f"{tag}: log10eps [{le0},{le1}] R={R}: certified {vol(out['cert']):.3f} fail {vol(out['fail']):.3f} open {vol(out['open']):.3f} ({len(out['cert'])} boxes, {time.time()-tt:.0f}s)",flush=True)
    json.dump(out,open(f'cov_{tag}.json','w'))
if __name__=='__main__':
    a=sys.argv; go(float(a[1]),float(a[2]),float(a[3]),int(a[4]),int(a[5]),a[6])
