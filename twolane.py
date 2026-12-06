"""Two-lane skeleton: start in the middle low plane (L90), go down one half of the ladder visiting every
other rung (lane A), drop to the low plane at the end (L0), come back up visiting the remaining rungs
(lane B), then continue through the other half of the ladder to the last low plane (L180).
Same number of shell changes (4) as the classic skeleton; the lanes give freedom to pick rungs by phase.
usage: python twolane.py instance out.json side parity
   side=+1: lanes in the 0..90 half (end at L180);  side=-1: lanes in the 90..180 half (end at L0)
"""
import json, sys
import numpy as np
from astro import Problem
from skel import greedy_segments
import solver

P = Problem(sys.argv[1]); out = sys.argv[2]; side = int(sys.argv[3]); parity = int(sys.argv[4])
el = P.elements; low = el[:, 0] < 1e7; inc = np.degrees(el[:, 2])
key_up = inc.copy(); key_dn = -inc
L = {c: np.where(low & (np.abs(inc - c) < 45))[0] for c in (0.0, 90.0, 180.0)}
H = np.where(~low)[0]
near = lambda c: H[np.abs(inc[H] - c) < 2.5]
if side == +1:          # lanes on 0..90
    lane_c, far_c = 0.0, 180.0
    rungs = H[(inc[H] >= 2.5) & (inc[H] <= 87.5)]
    rest = H[inc[H] > 87.5]                                 # H90 cluster + upper half + H180
    kA, kB = key_dn, key_up                                  # lane A goes down, lane B up
else:                   # lanes on 90..180
    lane_c, far_c = 180.0, 0.0
    rungs = H[(inc[H] >= 92.5) & (inc[H] <= 177.5)]
    rest = H[inc[H] < 92.5]
    kA, kB = key_up, key_dn
r_sorted = rungs[np.argsort(kA[rungs])]                     # in lane A direction
laneA = [int(x) for i, x in enumerate(r_sorted) if i % 2 == parity] + [int(x) for x in near(lane_c)[np.argsort(kA[near(lane_c)])]]
laneB = [int(x) for x in r_sorted[::-1] if int(x) not in set(laneA)]
rest_sorted = [int(x) for x in rest[np.argsort(kB[rest])]]
asc = lambda arr, k: [int(x) for x in np.asarray(arr)[np.argsort(k[arr])]]
segs = [(asc(L[90.0], key_up), key_up, False), (laneA, kA, True), (asc(L[lane_c], key_up), key_up, True),
        (laneB, kB, True), (rest_sorted, kB, False), (asc(L[far_c], key_up), key_up, True)]
print("segment sizes", [len(s[0]) for s in segs], flush=True)
sol = greedy_segments(P, segs)
if sol is None:
    print("greedy failed"); sys.exit(1)
exc = sum(d > P.p["dv_max"] for d in sol["dv"])
print(f"f = {sol['f']:.3f}  exceptions {exc}  N {len(sol['route'])}/{P.N}")
json.dump(dict(x=solver.to_x(sol), f=sol["f"]), open(out, "w"))
