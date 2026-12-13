"""Theorem 2': validated region eps in [0.3,0.999], omega,sigma in [e^-2.3,e^2.3]."""
import os, subprocess, sys
import os as _o, sys as _s; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from _common import ROOT
subprocess.run([sys.executable,os.path.join(ROOT,'delta0','adapt.py'),'0.3','0.999','2.3','10','100000'],cwd=os.path.join(ROOT,'delta0'))
