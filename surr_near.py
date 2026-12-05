import json,sys,time,numpy as np
from astro import Problem, DAY2SEC
from solver import Router
P=Problem(sys.argv[1]); E=P.elements; N=int(sys.argv[2]); out=sys.argv[3]
rng=np.random.default_rng(int(sys.argv[4]))
inc=np.degrees(E[:,2]); hi=np.where(E[:,0]>1e7)[0]; u0=E[:,4]+E[:,5]; nn=P.eph.n*DAY2SEC
R=Router(P); R.max_level=2; S=[]; t0=time.time()
while len(S)<N:
    i=int(rng.choice(hi)); t=rng.uniform(0,300)
    d=np.degrees(np.angle(np.exp(1j*(u0[hi]-u0[i]+(nn[hi]-nn[i])*t))))
    c=hi[(abs(d)<12)&(abs(inc[hi]-inc[i])<9.5)&(hi!=i)]
    if len(c)==0: continue
    j=int(rng.choice(c))
    r=R.earliest(i,j,t,100.0,best_known=t+8)
    S.append((i,j,t,(r[0]+r[1]-t) if r else 99.0))
json.dump(S,open(out,'w')); print(len(S),time.time()-t0)
