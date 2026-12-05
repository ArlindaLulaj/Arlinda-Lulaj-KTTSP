"""Independent check: integrate the two-body ODE (scipy, rtol 1e-11) for every leg of a solution and
recompute dV = |v1 - v_dep| + |v(tof) - v_arr| and the position miss at arrival."""
import json, sys
import numpy as np
from scipy.integrate import solve_ivp
from astro import Problem, MU, DAY2SEC, lambert_min_dv

P = Problem(sys.argv[1]); x = json.load(open(sys.argv[2]))["x"]; n = P.N - 1
t, tof, pi = np.array(x[:n]), np.array(x[n:2*n]), np.array(x[2*n:]).astype(int)
r1, vd = P.eph.rv(pi[:-1], t); r2, va = P.eph.rv(pi[1:], t + tof)
dv, v1 = lambert_min_dv(r1, r2, tof * DAY2SEC, vd, va, 20, return_v1=True)
f = lambda _, y: np.r_[y[3:], -MU * y[:3] / np.linalg.norm(y[:3]) ** 3]
legs = range(n) if len(sys.argv) < 4 else np.random.default_rng(0).choice(n, int(sys.argv[3]), replace=False)
worst_miss, worst_ddv, maxdv_norm, exc = 0, 0, 0, 0
for k in legs:
    sol = solve_ivp(f, (0, tof[k] * DAY2SEC), np.r_[r1[k], v1[k]], rtol=1e-11, atol=1e-6, method="DOP853")
    yf = sol.y[:, -1]
    miss = np.linalg.norm(yf[:3] - r2[k])
    dvi = np.linalg.norm(v1[k] - vd[k]) + np.linalg.norm(yf[3:] - va[k])
    worst_miss = max(worst_miss, miss); worst_ddv = max(worst_ddv, abs(dvi - dv[k]))
    if dvi > P.p["dv_max"]: exc += 1
    else: maxdv_norm = max(maxdv_norm, dvi)
print(f"legs checked {len(legs)}: max position miss {worst_miss:.3f} m, max |dV diff| {worst_ddv:.2e} m/s, "
      f"max normal dV {maxdv_norm:.3f}, legs > dv_max: {exc}")
