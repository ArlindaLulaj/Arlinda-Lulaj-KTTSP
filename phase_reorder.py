"""Re-order each plane-cluster segment of a route by orbital phase (ring order), trying both directions
and every rotation; keep a change only if the fully re-timed route finishes earlier."""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from improve import retime

P = Problem(sys.argv[1]); d = json.load(open(sys.argv[2])); x = d["x"]; n = P.N - 1
route = [int(v) for v in x[2*n:]]; dep, tof = list(x[:n]), list(x[n:2*n])
el = P.elements; low = el[:, 0] < 1e7; inc = np.degrees(el[:, 2])
dvv = P.dv(route[:-1], route[1:], dep, tof)
exc_pairs = {(route[k], route[k+1]) for k in range(n) if dvv[k] > P.p["dv_max"]}
def excset(r): return {k for k in range(len(r)-1) if (r[k], r[k+1]) in exc_pairs or low[r[k]] != low[r[k+1]]}
def cl(i):
    for c in (0., 90., 180.):
        if abs(inc[i] - c) < 2.5: return (bool(low[i]), c)
    return None
# maximal runs of the same cluster
segs = []; k = 0
while k < len(route):
    c = cl(route[k]); j = k
    while j + 1 < len(route) and c is not None and cl(route[j+1]) == c: j += 1
    if c is not None and j - k + 1 >= 4: segs.append((k, j))
    k = j + 1
best = dict(route=route, dep=dep, tof=tof, f=dep[-1] + tof[-1])
print("start f", best["f"], "segments", [(a, b) for a, b in segs], flush=True)
t0 = time.time()
for (a, b) in segs:
    r = best["route"]; seg = r[a:b+1]
    # inner part keeps its first element fixed if it follows an exception leg? -> try all rotations anyway
    tseg = best["dep"][a] if a < n else 0.0
    pos, _ = P.eph.rv(np.array(seg), np.full(len(seg), tseg))
    h = P.eph.h[seg].mean(0); h /= np.linalg.norm(h)
    e1 = pos[0] - h * (pos[0] @ h); e1 /= np.linalg.norm(e1); e2 = np.cross(h, e1)
    ang = np.arctan2(pos @ e2, pos @ e1)
    ring = [seg[i] for i in np.argsort(ang)]
    cands = []
    for direction in (ring, ring[::-1]):
        for s in range(len(direction)):
            cands.append(direction[s:] + direction[:s])
    first_changed = a
    pre = (best["dep"][:max(a-1, 0)], best["tof"][:max(a-1, 0)], [0]*max(a-1, 0)) if a > 1 else None
    found = None
    for c in cands:
        nr = r[:a] + c + r[b+1:]
        s = retime(P, nr, excset(nr), prefix=pre)
        if s and s["f"] < best["f"] - 1e-6 and (found is None or s["f"] < found["f"]):
            found = s
    if found:
        best = found
    print(f"  segment {a}-{b} ({len(seg)} tomatoes): f = {best['f']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(dict(x=solver.to_x(best), f=best["f"]), open(sys.argv[3], "w"))
