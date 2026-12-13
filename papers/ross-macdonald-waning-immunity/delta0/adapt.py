import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0,_os.path.join(_ROOT,'delta0'))
import numpy as np, time, json
from vregion import run, I, hlow
def center_bad(e0,e1,o0,o1,s0,s1):
    E=(e0+e1)/2; O=np.exp((o0+o1)/2); S=np.exp((s0+s1)/2)
    rho=(1-E)/(O+E); n=S+1+rho; Tm=(n/S)**(1/3); t=np.linspace(0,Tm,3000)
    z=lambda x:I(np.full_like(t,x)); return hlow(z(E),z(O),z(S),I(t)).min()<0
def go(Ea,Eb,R,D,cap):
    out={'cert':[], 'fail':[], 'open':[]}; tt=time.time()
    st=[(Ea,Eb,-R,R,-R,R,0)]
    while st:
        b=st.pop(); e0,e1,o0,o1,s0,s1,d=b
        if center_bad(*b[:6]) and d>=D-2: out['fail'].append(b); continue
        r=run(e0,e1,np.exp(o0),np.exp(o1),np.exp(s0),np.exp(s1),cap=cap)
        if r[0]=='CERTIFIED': out['cert'].append(b); continue
        if d>=D: out['open'].append(b); continue
        w=[(e1-e0)/(Eb-Ea),(o1-o0)/(2*R),(s1-s0)/(2*R)]; k=int(np.argmax(w))
        lo=[e0,o0,s0]; hi=[e1,o1,s1]; m=(lo[k]+hi[k])/2
        h1=hi.copy(); h1[k]=m; l2=lo.copy(); l2[k]=m
        st.append((lo[0],h1[0],lo[1],h1[1],lo[2],h1[2],d+1)); st.append((l2[0],hi[0],l2[1],hi[1],l2[2],hi[2],d+1))
    vol=lambda L:sum((b[1]-b[0])*(b[3]-b[2])*(b[5]-b[4]) for b in L)/((Eb-Ea)*4*R*R)
    print(f"R={R} eps=[{Ea},{Eb}] certified {vol(out['cert']):.3f} failed(pointwise) {vol(out['fail']):.3f} open {vol(out['open']):.3f} boxes {len(out['cert'])} time {time.time()-tt:.0f}s",flush=True)
    json.dump(out,open(f'cov_R{R}.json','w'))
if __name__=='__main__': go(float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
