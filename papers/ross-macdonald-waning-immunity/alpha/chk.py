import numpy as np, sys; sys.path.insert(0,'.')
from h3 import hmin,best
from scan import m
rng=np.random.default_rng(5)
# consistency: whenever 1-D condition holds, 2-D brute force must be >= 0
bad=0
for _ in range(60):
    E=10**rng.uniform(-6,0);O=np.exp(rng.uniform(-4.6,4.6));S=np.exp(rng.uniform(-4.6,4.6))
    v,a=best(E,O,S)
    if v>=0 and m(E,O,S,a,400)< -1e-9: bad+=1; print('INCONSISTENT',E,O,S,a)
print('inconsistencies',bad)
for R,lab in [(4.6,'R4.6'),(9.2,'R9.2')]:
    K=300; ok0=ok=0
    for _ in range(K):
        E=10**rng.uniform(-8,0);O=np.exp(rng.uniform(-R,R));S=np.exp(rng.uniform(-R,R))
        ok0+=hmin(E,O,S,0,800)>=0; ok+=best(E,O,S)[0]>=0
    print(lab,'eps log-uniform 1e-8..1: alpha0',ok0/K,' best',ok/K)
