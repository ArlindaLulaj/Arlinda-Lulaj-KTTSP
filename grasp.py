"""GRASP: randomised greedy (random choice among candidates arriving within alpha days of the earliest)."""
import json, sys, time
import numpy as np
from astro import Problem
import solver
path, out, budget, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
base = json.loads(sys.argv[5])
P = Problem(path); rng = np.random.default_rng(seed)
inc = np.degrees(P.elements[:, 2]); low = P.elements[:, 0] < 1e7
h90 = np.sort(inc[~low & (np.abs(inc - 90) < 2.5)])
res = []; t0 = time.time(); it = 0
while time.time() - t0 < budget:
    p = dict(base)
    p["alpha"] = float(rng.choice([0.02, 0.05, 0.1, 0.2]))
    p["K"] = int(rng.integers(5, 10)); p["w"] = float(rng.choice([3.0, 10.0]))
    if rng.random() < 0.5: p["split"] = float(rng.choice(h90[:-1]) + 1e-9)
    if rng.random() < 0.3: p.pop("start", None)
    try:
        sol = solver.greedy(P, log=False, rng=rng, **p)
    except Exception as e:
        continue
    it += 1; res.append((sol["f"], it))
    json.dump(dict(x=solver.to_x(sol), f=sol["f"], params={k: v for k, v in p.items()}), open(f"{out}_{it:03d}.json", "w"))
    print(f"[{it}] f={sol['f']:.3f} {p} ({time.time()-t0:.0f}s)", flush=True)
res.sort(); print("best", res[:5])
