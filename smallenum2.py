"""Small instance: exhaustive enumeration of route STRUCTURES.
In the small instance the ladder rungs are 6 deg apart, so a normal leg can only reach the neighbouring rung:
every high-shell path is a set of contiguous inclination intervals traversed monotonically.  A route is
  low A -> [exc] -> high path -> [exc] -> low B -> [exc] -> high path -> [exc] -> low C
with the chain of high tomatoes cut into 3 intervals (the spare exception joins two of them).
We enumerate low-plane orders, cut points, interval order/direction and the position of B, filter by
geometric reach, and time every candidate EXACTLY (earliest arrival, FIFO-optimal for a fixed order).
usage: python smallenum.py instance out.json [reach_low_deg] [reach_jump_deg] [worker k/K]
"""
import itertools, json, sys, time
import numpy as np
from astro import Problem
from solver import Router, to_x

P = Problem(sys.argv[1]); OUT = sys.argv[2]
RL = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
RJ = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
wk, WK = (map(int, sys.argv[5].split('/')) if len(sys.argv) > 5 else (0, 1))
E = P.elements; inc = np.degrees(E[:, 2]); low = E[:, 0] < 1e7
H = [int(i) for i in np.argsort(inc) if not low[i]]; m = len(H)
LOW = {c: [int(i) for i in np.where(low & (np.abs(inc - c) < 45))[0]] for c in (0.0, 90.0, 180.0)}
R = Router(P); R.max_level = 3
DMAX, DEXC = P.p["dv_max"], P.p["dv_exc"]


def timed(route, exc_legs, cap):
    t = 0.0; D, F = [], []
    for k in range(len(route) - 1):
        r = R.earliest(route[k], route[k + 1], t, DEXC if k in exc_legs else DMAX)
        if r is None: return None
        D.append(r[0]); F.append(r[1]); t = r[0] + r[1]
        if t >= cap: return None
    return t, D, F


def low_block(c, t_hint=None):
    return LOW[c]          # internal order fixed (3 tomatoes); DP polishing fixes it later


cands = []
for A, B, C in itertools.permutations((0.0, 90.0, 180.0)):
    for c1 in range(1, m):
        for c2 in range(c1, m):
            ivs = [H[:c1], H[c1:c2], H[c2:]]
            ivs = [iv for iv in ivs if iv]
            for order in itertools.permutations(range(len(ivs))):
                for dirs in itertools.product((1, -1), repeat=len(ivs)):
                    seq = [ivs[o][::d] for o, d in zip(order, dirs)]
                    for bpos in range(1, len(seq)):          # low B inserted before seq[bpos]
                        p1, p2 = seq[:bpos], seq[bpos:]
                        if len(ivs) == 3 and (len(p1) > 2 or len(p2) > 2): pass
                        jumps = [(a[-1], b[0]) for path in (p1, p2) for a, b in zip(path[:-1], path[1:])]
                        if len(jumps) > 1: continue
                        if any(abs(inc[x] - inc[y]) > RJ for x, y in jumps): continue
                        f1, l1, f2, l2 = p1[0][0], p1[-1][-1], p2[0][0], p2[-1][-1]
                        if abs(inc[f1] - A) > RL or abs(inc[l1] - B) > RL or abs(inc[f2] - B) > RL or abs(inc[l2] - C) > RL:
                            continue
                        cands.append((A, B, C, p1, p2))
print("feasible structures:", len(cands), flush=True)
cands = cands[wk::WK]
best = (1e9, None); T0 = time.time(); ALL = []
for ci, (A, B, C, p1, p2) in enumerate(cands):
    route = low_block(A) + [x for iv in p1 for x in iv] + low_block(B) + [x for iv in p2 for x in iv] + low_block(C)
    if len(set(route)) != P.N: continue
    # exceptional legs: the four shell changes + the spare jump (if any)
    exc = set(); pos = 0
    nA = len(LOW[A]); n1 = sum(len(iv) for iv in p1); nB = len(LOW[B]); n2 = sum(len(iv) for iv in p2)
    exc |= {nA - 1, nA + n1 - 1, nA + n1 + nB - 1, nA + n1 + nB + n2 - 1}
    k = nA
    for path, start in ((p1, nA), (p2, nA + n1 + nB)):
        k = start
        for iv in path[:-1]:
            k += len(iv); exc.add(k - 1)
    if len(exc) > 5: continue
    res = timed(route, exc, 1e9)
    if res: ALL.append((res[0], route, sorted(exc)))
    if res and res[0] < best[0]:
        best = (res[0], route)
        json.dump(dict(x=to_x(dict(route=route, dep=res[1], tof=res[2])), f=res[0]), open(OUT, "w"))
        print(f"[{ci}/{len(cands)}] new best f = {res[0]:.3f}  low order {A:.0f}-{B:.0f}-{C:.0f}  "
              f"p1 {[ (round(inc[iv[0]]),round(inc[iv[-1]])) for iv in p1]} p2 {[ (round(inc[iv[0]]),round(inc[iv[-1]])) for iv in p2]}  [{time.time()-T0:.0f}s]", flush=True)
    if ci % 500 == 0: print(f"  {ci} done [{time.time()-T0:.0f}s]", flush=True)
print("best", best[0]); ALL.sort(key=lambda z: z[0]); json.dump(ALL[:60], open(OUT.replace(".json", "_all.json"), "w"))
