"""Retime with a smaller safety margin, never worse than the original timing (keeps the old leg when it is
still available and earlier)."""
import json,sys
import numpy as np
from astro import Problem; import solver
from solver import Router
P=Problem(sys.argv[1]); x=json.load(open(sys.argv[2]))['x']; n=P.N-1; route=[int(v) for v in x[2*n:]]
D0=list(x[:n]); F0=list(x[n:2*n])
dv=P.dv(route[:-1],route[1:],D0,F0); exc={k for k in range(n) if dv[k]>100}
R=Router(P); R.max_level=2
t=0.0; D=[]; F=[]; used_old=0
for k in range(n):
    thr=P.p["dv_exc"] if k in exc else P.p["dv_max"]
    r=R.earliest(route[k],route[k+1],t,thr)
    cand=[]
    if r is not None: cand.append((r[0]+r[1],r[0],r[1]))
    if D0[k]>=t-1e-12: cand.append((D0[k]+F0[k],D0[k],F0[k]))
    a,d,f=min(cand); used_old+= (cand[-1][0]==a and len(cand)>1 and r is not None and a<r[0]+r[1])
    D.append(d); F.append(f); t=a
print('margin',solver.MARGIN,'f',round(t,4),'old legs kept',used_old)
json.dump(dict(x=solver.to_x(dict(route=route,dep=D,tof=F)),f=t),open(sys.argv[3],'w'))
