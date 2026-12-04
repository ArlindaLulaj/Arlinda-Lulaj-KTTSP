"""Post-optimisation for a fixed visiting order.

Key fact: since waiting is allowed, for a FIXED order "arrive as early as possible at every tomato"
is optimal (arriving earlier never hurts). So for a given route, retime() = optimal timing (up to grid
resolution). We then try to spend the spare exceptional manoeuvre where it saves the most time.
"""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from solver import Router


def retime(P, route, exc_legs, res=1, t_start=None, prefix=None):
    """Earliest-arrival timing for a fixed route. exc_legs: set of leg indices allowed dv_exc."""
    R = Router(P)
    R.res = res
    dep, tof, dv = [], [], []
    t = P.p["t0"]
    k0 = 0
    if prefix is not None:                       # reuse an unchanged prefix
        dep, tof, dv = [list(a) for a in prefix]
        k0 = len(dep)
        t = dep[-1] + tof[-1]
    for k in range(k0, len(route) - 1):
        thr = P.p["dv_exc"] if k in exc_legs else P.p["dv_max"]
        r = R.earliest(route[k], route[k + 1], t, thr)
        if r is None:
            return None
        dep.append(r[0]); tof.append(r[1]); dv.append(r[2])
        t = r[0] + r[1]
    return dict(route=list(route), dep=dep, tof=tof, dv=dv, f=t)


def spend_spare_exception(P, sol, top=4, log=True):
    """Try using one more exceptional manoeuvre on the legs where it gains the most locally."""
    used = {k for k, d in enumerate(sol["dv"]) if d > P.p["dv_max"]}
    spare = P.p["n_exc"] - len(used)
    best = sol
    R = Router(P)
    for _ in range(spare):
        route = best["route"]
        gains = []
        for k in range(len(route) - 1):
            if k in used:
                continue
            t_ready = P.p["t0"] if k == 0 else best["dep"][k - 1] + best["tof"][k - 1]
            r = R.earliest(route[k], route[k + 1], t_ready, P.p["dv_exc"])
            if r is not None:
                gains.append((best["dep"][k] + best["tof"][k] - (r[0] + r[1]), k))
        gains.sort(reverse=True)
        cand_best = best
        for g, k in gains[:top]:
            pre = (best["dep"][:k], best["tof"][:k], best["dv"][:k])
            s = retime(P, route, used | {k}, prefix=pre)
            if log:
                print(f"   exc on leg {k}: local gain {g:.2f} d -> f={s['f'] if s else None}", flush=True)
            if s and s["f"] < cand_best["f"]:
                cand_best = s; kbest = k
        if cand_best is best:
            break
        best = cand_best
        used.add(kbest)
    return best


if __name__ == "__main__":
    P = Problem(sys.argv[1])
    d = json.load(open(sys.argv[2]))
    x = d["x"]; n = P.N - 1
    sol = dict(dep=x[:n], tof=x[n:2 * n], route=[int(v) for v in x[2 * n:]], f=d["f"])
    sol["dv"] = list(P.dv(sol["route"][:-1], sol["route"][1:], sol["dep"], sol["tof"]))
    t0 = time.time()
    top = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    s2 = spend_spare_exception(P, sol, top=top)
    print(f"f: {sol['f']:.3f} -> {s2['f']:.3f}  ({time.time()-t0:.0f}s)")
    json.dump(dict(x=solver.to_x(s2), f=s2["f"]), open(sys.argv[3], "w"))
