import numpy as np
def m(E,O,S,al,N=500):
    rho=(1-E)/(O+E); n=S+1+rho; wr=O*rho; Q=O*(1+O)*(1-E)/((O+E)**2*n)
    c1=(1-E)*(1+rho); c2=(1-E)*S
    Tm=(n/S)**(1/3); t=np.linspace(1e-3,Tm*(1-1e-9),N)[:,None]; u=t**3; p=u-1
    Y=n*(1-S*u/n)/rho; s=np.linspace(1e-4,1,N)[None,:]; y=s*Y; q=y-1
    g=(t-1)**2*(3*t*t+2*t+1)/t**3; w=1-S*u/n
    yF=y*(g+E*S*p*p/u)+Q*y*q*q-wr*w*p*q*y/u+al*(c1*q*q+c2*p*q)
    return (yF/(p*p+q*q+1e-30)).min()
import sys
for E,O,S in [(2e-5,.31,.18),(0.05,.2,.2),(0.1,1,1),(0.01,5,.1),(0.01,.1,5)]:
    best=max(((m(E,O,S,a),a) for a in [0]+list(np.geomspace(1e-4,100,25))))
    print(E,O,S,'alpha0:',round(m(E,O,S,0),4),'best:',best)
