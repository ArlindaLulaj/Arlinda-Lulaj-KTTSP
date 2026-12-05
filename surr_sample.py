import json,sys,time,numpy as np
from astro import Problem
from solver import Router
P=Problem(sys.argv[1]); E=P.elements; N=int(sys.argv[2]); out=sys.argv[3]
rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 0)
inc=np.degrees(E[:,2]); hi=np.where(E[:,0]>1e7)[0]
R=Router(P); R.max_level=2
S=[]; t0=time.time()
while len(S)<N:
    i,j=rng.choice(hi,2,replace=False)
    if abs(inc[i]-inc[j])>9.5: continue
    t=rng.uniform(0,300)
    r=R.earliest(int(i),int(j),t,100.0,best_known=t+8)
    S.append((int(i),int(j),t, (r[0]+r[1]-t) if r else 99.0))
json.dump(S,open(out,'w')); print(len(S),time.time()-t0)
