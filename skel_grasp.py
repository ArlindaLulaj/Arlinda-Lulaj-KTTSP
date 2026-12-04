"""GRASP over a fixed skeleton: many randomised greedy constructions, keep the top ones."""
import json, sys, time
import numpy as np
from astro import Problem
import solver, skel
P = Problem(sys.argv[1]); outp = sys.argv[2]; budget = float(sys.argv[3]); seed = int(sys.argv[4])
direction, split_s, a_sel, Lb_sel = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
segs = None
mode = sys.argv[9] if len(sys.argv) > 9 else "lane"
gen = skel.lane_skeletons(P, direction, split_s) if mode == "lane" else skel.skeletons(P, direction)
pat = f"a={a_sel} Lb={Lb_sel} " if mode == "lane" else f"jump a={a_sel} b={Lb_sel} "
for name, sg in gen:
    if pat in name + " ":
        segs = sg; break
assert segs is not None
rng = np.random.default_rng(seed); t0 = time.time(); res = []; it = 0
starts = list(segs[0][0])
while time.time() - t0 < budget:
    if len(sys.argv) > 10 and sys.argv[10] == "narrow":
        p = dict(K=int(rng.integers(5, 8)), w=3.0, D_high=5.0, D_low=2.5,
                 alpha=float(rng.choice([0.0, 0.005, 0.01, 0.02])), start=int(rng.choice(starts)))
    else:
      p = dict(K=int(rng.integers(4, 10)), w=float(rng.choice([1.0, 3.0, 10.0])), D_high=float(rng.choice([4.0, 5.0, 6.5])),
             D_low=float(rng.choice([2.0, 2.5, 3.5])), alpha=float(rng.choice([0.0, 0.02, 0.05, 0.1, 0.2])),
             start=int(rng.choice(starts)))
    try:
        sol = skel.greedy_segments(P, segs, rng=rng, **p)
    except Exception:
        sol = None
    it += 1
    if sol is None or len(sol['route']) != P.N or sum(d > P.p['dv_max'] for d in sol['dv']) > P.p['n_exc']:
        continue
    res.append(sol['f'])
    if len(res) == 1 or sol['f'] <= sorted(res)[min(4, len(res) - 1)]:
        json.dump(dict(x=solver.to_x(sol), f=sol['f'], params=p), open(f"{outp}_{sol['f']:.3f}.json", "w"))
    print(f"[{it}] {sol['f']:.3f} {p} ({time.time()-t0:.0f}s)", flush=True)
print("best", sorted(res)[:5])
