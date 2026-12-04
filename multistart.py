"""Randomised multi-start of the greedy (direction, start tomato, H90 split, K, proxy weight)."""
import json, sys, time
import numpy as np
from astro import Problem
import solver

path, out, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
import os
DH_CHOICES = [float(v) for v in os.environ.get('DH', '5.0').split(',')]
P = Problem(path)
rng = np.random.default_rng(seed)
inc = np.degrees(P.elements[:, 2]); low = P.elements[:, 0] < 1e7
h90 = np.sort(inc[~low & (np.abs(inc - 90) < 2.5)])
best = None
try:
    best = json.load(open(out))
except Exception:
    pass
t0 = time.time(); it = 0
while time.time() - t0 < budget:
    force = sys.argv[5] if len(sys.argv) > 5 else None
    rev = bool(rng.integers(2)) if force is None else (force == 'rev')
    sweeps, _ = solver.clusters(P)
    first = sweeps[4] if rev else sweeps[0]
    start = int(rng.choice(first))
    split = float(rng.choice(h90[:-1]) + 1e-9) if len(h90) > 1 else 90.0
    K = int(rng.integers(4, 9)); w = float(rng.choice([3.0, 10.0, 30.0]))
    solver.DHIGH = float(rng.choice(DH_CHOICES))
    try:
        sol = solver.greedy(P, K=K, start=start, log=False, reverse=rev, split=split, w=w)
    except Exception as e:
        print("fail", e); continue
    it += 1
    tag = dict(rev=rev, start=start, split=round(split, 3), K=K, w=w, DH=solver.DHIGH)
    print(f"[{it}] f={sol['f']:.3f} {tag} ({time.time()-t0:.0f}s)", flush=True)
    if best is None or sol["f"] < best["f"]:
        best = dict(x=solver.to_x(sol), f=sol["f"], params=tag)
        json.dump(best, open(out, "w"))
print("best", best["f"], best.get("params"))
