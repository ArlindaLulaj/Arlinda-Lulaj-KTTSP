"""Balas-Simonetti dynamic programming over a base route.

Neighbourhood: all orders in which, for base positions i < j with j >= i + k, item i still comes before item j
(every tomato moves at most ~k positions). Because waiting is allowed (FIFO), the state
(boundary b, placed-mask in window [b, b+k), last item) is dominated by its earliest arrival time,
so the DP returns the OPTIMAL order inside this neighbourhood (up to the earliest-arrival search accuracy).
"""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from solver import Router

LIM_HIGH, LIM_LOW = 9.0, 4.5   # max inclination difference (deg) tried for a direct leg
EXC_HIGH, EXC_LOW = 25.0, 8.0  # ... for a leg flown with the spare exceptional manoeuvre


def bsdp(P, route, dep, tof, k=5, log=True, t_start=None, fix_first=False):
    n = len(route)
    R = Router(P)
    low = P.elements[:, 0] < 1e7
    inc = np.degrees(P.elements[:, 2])
    dv = P.dv(route[:-1], route[1:], dep, tof)
    base_exc = {(route[i], route[i + 1]) for i in range(n - 1) if low[route[i]] != low[route[i + 1]]}
    n_free = P.p["n_exc"] - len(base_exc)
    # the base route's own legs are always an option (the grid search can miss some of them)
    base_leg = {(route[i], route[i + 1]): (dep[i], tof[i], dv[i]) for i in range(n - 1)}

    def thr(u, v):
        if (u, v) in base_exc:
            return P.p["dv_exc"]
        return P.p["dv_max"]

    def ok_exc(u, v):
        return low[u] == low[v] and abs(inc[u] - inc[v]) <= (EXC_LOW if low[u] else EXC_HIGH)

    def ok(u, v):
        if (u, v) in base_exc or (u, v) in base_leg:
            return True
        if low[u] != low[v]:
            return False
        return abs(inc[u] - inc[v]) <= (LIM_LOW if low[u] else LIM_HIGH)

    # state key: (b, mask, last_pos) ; mask bit i => base position b+i placed (bit0 always 0)
    # value: (arrival, prev_key, leg)
    layer = {}
    for j in (range(1) if fix_first else range(min(k, n))):
        b, mask = 0, 1 << j
        if j == 0:
            b, mask = 1, 0
            while mask & 1:
                b += 1; mask >>= 1
        layer[(b, mask, j, 0)] = (P.p["t0"] if t_start is None else t_start, None, None)
    history = [layer]
    t0 = time.time()
    calls = 0
    for p in range(1, n):
        nxt = {}
        for key, (t, _, _) in layer.items():
            b, mask, last, e = key
            u = route[last]
            for off in range(k):
                j = b + off
                if j >= n:
                    break
                if mask >> off & 1:
                    continue
                v = route[j]
                nm = mask | (1 << off)
                nb = b
                while nm & 1:
                    nb += 1; nm >>= 1
                opts = []
                if ok(u, v):
                    opts.append((thr(u, v), e))
                if e < n_free and ok_exc(u, v):
                    opts.append((P.p["dv_exc"], e + 1))
                for th, ne in opts:
                    r = R.earliest(u, v, t, th)
                    calls += 1
                    bl = base_leg.get((u, v))
                    if ne == e and bl is not None and bl[2] <= th and bl[0] >= t - 1e-12 and (r is None or bl[0] + bl[1] < r[0] + r[1]):
                        r = bl
                    if r is None:
                        continue
                    a = r[0] + r[1]
                    nk = (nb, nm, j, ne)
                    if nk not in nxt or a < nxt[nk][0]:
                        nxt[nk] = (a, key, r)
        if not nxt:
            raise RuntimeError(f"DP died at layer {p}")
        history.append(nxt)
        layer = nxt
        if log and p % 25 == 0:
            print(f"  layer {p}/{n-1}: {len(layer)} states, best t={min(v[0] for v in layer.values()):.2f}, "
                  f"{calls} lambert searches ({time.time()-t0:.0f}s)", flush=True)
    # final: all placed -> b == n
    finals = {key: v for key, v in layer.items() if key[0] == n}
    key = min(finals, key=lambda kk: finals[kk][0])
    f = finals[key][0]
    order, legs = [], []
    for p in range(n - 1, -1, -1):
        a, prev, leg = history[p][key]
        order.append(route[key[2]])
        if leg is not None:
            legs.append(leg)
        key = prev
    order.reverse(); legs.reverse()
    return dict(route=order, dep=[l[0] for l in legs], tof=[l[1] for l in legs], dv=[l[2] for l in legs], f=f)


if __name__ == "__main__":
    P = Problem(sys.argv[1])
    d = json.load(open(sys.argv[2])); x = d["x"]; n = P.N - 1
    route = [int(v) for v in x[2 * n:]]; dep, tof = x[:n], x[n:2 * n]
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    t0 = time.time()
    print(f"base f = {dep[-1] + tof[-1]:.3f}, k = {k}", flush=True)
    sol = bsdp(P, route, dep, tof, k=k)
    print(f"DP f = {sol['f']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(dict(x=solver.to_x(sol), f=sol["f"]), open(sys.argv[3], "w"))
