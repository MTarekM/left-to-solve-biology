"""Theorem 7: validated global certificate. Usage: python thm7_global.py malaria|hp1"""
import sys, os, time, numpy as np
import os as _o, sys as _s; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from _common import add, ROOT; add('c4')
import global4d as g
which=sys.argv[1] if len(sys.argv)>1 else 'malaria'
P={'malaria':[0.0013281976358082085,0.0796918581484925,0.029087528224199764,0.2143588864223069],
   'hp1':[1.3662e-04,4.9885,0.18675,1.9140]}[which]
c=np.load(os.path.join(ROOT,'c4',{'malaria':'coef_MALk_L10.npy','hp1':'coef_HP1k_L10.npy'}[which]))
names='Wq,Vc,Qrr,Qrn,Qnn'.split(',')
print('parameters (eps,omega,d,sigma)=',P); print('weights',dict(zip(names,[float(x) for x in c])))
t=time.time(); res=g.certify_global(P,c,names,cap=150_000_000,verbose=False); print('RESULT',res[0],res[1],f'{time.time()-t:.1f}s')
