"""Segment re-ordering guided by a (locally time-frozen) cost matrix.

Between two exceptional manoeuvres the route is a path with fixed endpoints. We estimate, for every pair
(u, v) of nearby tomatoes in that segment, the leg duration c[u,v] = earliest arrival at v leaving u at the
time we currently are at u.  Moves (or-opt block moves, 2-opt reversals) that look good on the matrix are
then verified EXACTLY: the segment is retimed from the first changed position; since earliest arrival is
optimal (FIFO), arriving earlier at the fixed segment end can only help the rest of the route.

usage: python segtsp.py instance in.json out.json [minutes] [inc_window_deg]
"""
import json, sys, time
import numpy as np
from astro import Problem
from solver import Router, to_x

P = Problem(sys.argv[1])
d = json.load(open(sys.argv[2]))
OUT = sys.argv[3]
BUDGET = float(sys.argv[4]) * 60 if len(sys.argv) > 4 else 1800
WIN = float(sys.argv[5]) if len(sys.argv) > 5 else 12.0
POSW = int(sys.argv[6]) if len(sys.argv) > 6 else 10**9
n = P.N - 1
x = d["x"]
route = [int(v) for v in x[2 * n:]]
dep = list(x[:n]); tof = list(x[n:2 * n])
dv = list(P.dv(route[:-1], route[1:], dep, tof))
DVMAX, DVEXC = P.p["dv_max"], P.p["dv_exc"]
INC = np.degrees(P.elements[:, 2]); LOW = P.elements[:, 0] < 1e7
R = Router(P); R.max_level = 2
T0 = time.time()


def arrivals():
    return np.r_[0.0, np.array(dep) + np.array(tof)]


def exc_set(rt, dvv):
    return {(rt[k], rt[k + 1]) for k in range(len(rt) - 1) if dvv[k] > DVMAX}


def seg_retime(rt, p, e, t_start, cap):
    """earliest-arrival timing of rt[p..e] starting at t_start at rt[p]; None if not better than cap at e."""
    t = t_start; D, F, V = [], [], []
    for k in range(p, e):
        thr = DVEXC if (rt[k], rt[k + 1]) in EXC else DVMAX
        r = R.earliest(rt[k], rt[k + 1], t, thr, best_known=cap + 1e-9 if k == e - 1 else np.inf)
        if r is None:
            return None
        D.append(r[0]); F.append(r[1]); V.append(r[2]); t = r[0] + r[1]
    return (t, D, F, V) if t < cap - 1e-6 else None


EXC = exc_set(route, dv)
exc_pos = sorted(k for k in range(n) if dv[k] > DVMAX)
bounds = [-1] + exc_pos + [n]
segs = [(bounds[i] + 1, bounds[i + 1]) for i in range(len(bounds) - 1)]      # positions a..b, both fixed
segs = [s for s in segs if s[1] - s[0] >= 4]
segs.sort(key=lambda s: -(arrivals()[s[1]] - arrivals()[s[0]]))           # longest (in time) first
f_init = arrivals()[-1]
print(f"f={f_init:.3f}  segments:", [(a, b, round(arrivals()[b] - arrivals()[a], 1)) for a, b in segs], flush=True)


def cost_matrix(nodes, A):
    m = len(nodes); C = np.full((m, m), np.inf)
    for i in range(m):
        for j in range(m):
            if i == j or abs(i - j) > POSW or abs(INC[nodes[i]] - INC[nodes[j]]) > WIN or LOW[nodes[i]] != LOW[nodes[j]]:
                continue
            r = R.earliest(nodes[i], nodes[j], A[i], DVMAX, best_known=A[i] + 8.0)
            if r is not None:
                C[i, j] = r[0] + r[1] - A[i]
    return C


def candidate_moves(C):
    """matrix-improving moves on path 0..m-1 (endpoints fixed), as new orders, best first."""
    m = C.shape[0]; cur = list(range(m))
    pc = lambda o: sum(C[o[i], o[i + 1]] for i in range(m - 1))
    base = pc(cur); out = []
    for L in (1, 2, 3):
        for i in range(1, m - L):
            blk = cur[i:i + L]; rest = cur[:i] + cur[i + L:]
            for j in range(1, len(rest)):
                if j == i: continue
                o = rest[:j] + blk + rest[j:]
                g = base - pc(o)
                if g > 0.02: out.append((g, o))
    for i in range(1, m - 2):
        for j in range(i + 1, min(m - 1, i + 12)):
            o = cur[:i] + cur[i:j + 1][::-1] + cur[j + 1:]
            g = base - pc(o)
            if g > 0.02: out.append((g, o))
    out.sort(key=lambda z: -z[0])
    return out


def try_moves(a, b, C0, pos0):
    global route
    A = arrivals(); nodes = route[a:b + 1]; ix = [pos0[v] for v in nodes]
    moves = candidate_moves(C0[np.ix_(ix, ix)])
    for g, o in moves[:40]:
        if time.time() - T0 > BUDGET: return False
        new_nodes = [nodes[i] for i in o]
        p = next(i for i in range(len(o)) if o[i] != i)
        P0 = a + p - 1
        rt = route[:a] + new_nodes + route[b + 1:]
        res = seg_retime(rt, P0, b, A[P0], A[b])
        if res is None: continue
        tb, D, F, V = res
        route = rt
        dep[P0:b], tof[P0:b], dv[P0:b] = D, F, V
        tail = seg_retime(route, b, n, tb, np.inf)
        dep[b:], tof[b:], dv[b:] = tail[1], tail[2], tail[3]
        print(f"   seg {a}-{b}: +{A[b]-tb:.3f} d (matrix {g:.2f}) -> f={arrivals()[-1]:.3f}  [{time.time()-T0:.0f}s]", flush=True)
        json.dump(dict(x=to_x(dict(route=route, dep=dep, tof=tof)), f=arrivals()[-1]), open(OUT, "w"))
        return True
    return False


for rnd in range(20):
    any_imp = False
    for a, b in segs:
        if time.time() - T0 > BUDGET: break
        A = arrivals(); nodes0 = route[a:b + 1]
        t1 = time.time(); C0 = cost_matrix(nodes0, A[a:b + 1]); pos0 = {v: i for i, v in enumerate(nodes0)}
        print(f"round {rnd} seg {a}-{b}: matrix {time.time()-t1:.0f}s", flush=True)
        while try_moves(a, b, C0, pos0):
            any_imp = True
    if not any_imp or time.time() - T0 > BUDGET: break
print(f"done f {f_init:.3f} -> {arrivals()[-1]:.3f} in {time.time()-T0:.0f}s")
