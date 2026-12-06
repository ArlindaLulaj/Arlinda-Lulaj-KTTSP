"""Beam search over the visiting order (same route skeleton / sweeps as the greedy).

Greedy keeps 1 partial route; beam search keeps the B partial routes with the earliest arrival time
(each extended by its K best candidates). This handles the fact that the earliest next step is not
always the best for the rest of the route.
"""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from solver import Router, clusters
from lookahead import make_cands


def beam(P, B=10, K=4, start=None, reverse=False, split=90.0, w=3.0, log=True):
    R = Router(P)
    sweeps, _ = clusters(P, split)
    incl = np.degrees(P.elements[:, 2])
    if reverse:
        incl = -incl
        sweeps = [s[::-1] for s in sweeps[::-1]]
    thr_n, thr_e = P.p["dv_max"], P.p["dv_exc"]
    starts = [start] if start is not None else list(sweeps[0])
    # state: (t, route tuple, legs tuple, visited frozenset)
    beam_ = [(P.p["t0"], (s,), (), frozenset([s])) for s in starts]
    order = [s for sw in sweeps for s in sw]
    sweep_of = {}
    for si, sw in enumerate(sweeps):
        for s in sw:
            sweep_of[s] = si
    t0 = time.time()
    for depth in range(1, P.N):
        children = {}
        cutoff = np.inf
        for (t, route, legs, vis) in beam_:
            cur = route[-1]
            si = sweep_of[cur]
            rem = [k for k in sweeps[si] if k not in vis]
            thr = thr_n
            if not rem:
                si += 1
                rem = [k for k in sweeps[si] if k not in vis]
                thr = thr_e
            cand = make_cands(P, incl, cur, t, rem, K, w)
            for j in cand:
                r = R.earliest(cur, j, t, thr, best_known=cutoff)
                if r is None:
                    continue
                a = r[0] + r[1]
                key = (j, vis | {j})
                if key not in children or a < children[key][0]:
                    children[key] = (a, route + (j,), legs + (r,), vis | {j})
                    if len(children) >= B:
                        cutoff = sorted(c[0] for c in children.values())[B - 1]
        if not children:
            raise RuntimeError("beam died")
        beam_ = sorted(children.values(), key=lambda c: c[0])[:B]
        if log and depth % 10 == 0:
            print(f"  depth {depth}/{P.N-1}  best t={beam_[0][0]:.2f}  ({time.time()-t0:.0f}s)", flush=True)
    t, route, legs, _ = beam_[0]
    return dict(route=list(route), dep=[l[0] for l in legs], tof=[l[1] for l in legs],
                dv=[l[2] for l in legs], f=t, calls=R.calls)


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    P = Problem(path)
    t0 = time.time()
    sol = beam(P, **params)
    print(f"f = {sol['f']:.3f} d, exc = {sum(d > P.p['dv_max'] for d in sol['dv'])}, {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(x=solver.to_x(sol), f=sol["f"], params=params), open(out, "w"))
