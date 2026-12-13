"""Theorem 5: per-point validated certificate (search (A,B,C), then certify). Usage: python thm5_point.py <delta per day>"""
import sys, numpy as np
import os as _o, sys as _s; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from _common import add; add('rig','d4')
from cert5 import certify
from red4c import hmin
from lyap4 import eq
from scipy.optimize import differential_evolution
de=float(sys.argv[1]) if len(sys.argv)>1 else 1e-4
par=[1000/21900,3/10000,1/21900,1/30,1/365,5000/14,3/10000,1/14,de]; E=eq(par)
r=differential_evolution(lambda c:-hmin(par,E,[10**c[0],10**c[1],c[2]*10**c[1]],800),[(-12,8),(-12,8),(-4,4)],seed=1,maxiter=150,popsize=20,tol=1e-14)
abc=[10**r.x[0],10**r.x[1],r.x[2]*10**r.x[1]]; print('malaria, delta=',de,' (A,B,C)=',abc)
print('RESULT',certify(par,abc,cap=3_000_000)[0])
