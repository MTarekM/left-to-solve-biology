"""Theorem 4: numerical cross-check of the compound matrix, row-sum formulas and bound."""
import runpy, os
import os as _o, sys as _s; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from _common import ROOT
runpy.run_path(os.path.join(ROOT,'lm','verify4.py'),run_name='__main__')
