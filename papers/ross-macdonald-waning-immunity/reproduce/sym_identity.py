"""Exact symbolic decomposition of -dV/dt used in Theorem 5 (prints the residual, which must be a nonnegative square term)."""
import runpy, os
import os as _o, sys as _s; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from _common import ROOT
runpy.run_path(os.path.join(ROOT,'rig','sym.py'),run_name='__main__')
