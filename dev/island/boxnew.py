"""every newly built model with collision: is its visible box inside its collision box?"""
import sys,glob,collections,numpy as np; D=sys.argv[1:]; s=open('gnd/boxall.py').read().split("\nif __name__")[0]; exec(s)
for d in D:
    F=glob.glob(d+'/*.zdr')
    with ThreadPoolExecutor(6) as ex: R=list(ex.map(one,F))
    v=[r[1] for r in R if isinstance(r[1],tuple)]; e=[r for r in R if isinstance(r[1],str)]; a=np.array([x[0] for x in v] or [0]); print(d,'pieces',len(F),'with collision',len(v),'errors',e[:3],'visible sticks out >1 m',int((a>1).sum()),'worst %.2f m'%a.max())
