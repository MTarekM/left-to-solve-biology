import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def add(*dirs):
    for d in dirs: sys.path.insert(0,os.path.join(ROOT,d))
