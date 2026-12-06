"""Move the 'spare' exceptional manoeuvre (the one not needed for a shell change) to every other leg
and keep the best full re-timed result (exact: whole suffix re-timed)."""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from improve import retime

P = Problem(sys.argv[1]); d = json.load(open(sys.argv[2])); x = d["x"]; n = P.N - 1
route = [int(v) for v in x[2*n:]]; dep, tof = list(x[:n]), list(x[n:2*n])
low = P.elements[:, 0] < 1e7
dv = P.dv(route[:-1], route[1:], dep, tof)
shell = {k for k in range(n) if low[route[k]] != low[route[k+1]]}
spare = [k for k in range(n) if dv[k] > P.p["dv_max"] and k not in shell]
base = retime(P, route, shell | set(spare))
best = base; print("base", base["f"], "spare at", spare, flush=True)
t0 = time.time()
for k in range(n):
    if k in shell or k in spare: continue
    first = min([k] + spare)
    pre = (base["dep"][:first], base["tof"][:first], base["dv"][:first]) if first > 0 else None
    s = retime(P, route, shell | {k}, prefix=pre)
    if s and s["f"] < best["f"] - 1e-6:
        best = s; print(f"  spare -> leg {k}: f={s['f']:.3f} ({time.time()-t0:.0f}s)", flush=True)
print("final", best["f"])
json.dump(dict(x=solver.to_x(best), f=best["f"]), open(sys.argv[3], "w"))
