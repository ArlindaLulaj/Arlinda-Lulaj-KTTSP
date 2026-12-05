"""Verifikim me Lambert solver-in ORIGJINAL C++ të pykep (esa/pykep v2.6.4, i kompajluar në libpklam.so).

    python pykep_check.py problems/easy.kttsp solutions/submission_small.json
"""
import json, sys
import numpy as np
import astro
from astro import Problem, DAY2SEC

if not astro.USE_PYKEP_LAMBERT:
    sys.exit("libpklam.so mungon - shih pykep_lambert/BUILD.txt")

P = Problem(sys.argv[1])
d = json.load(open(sys.argv[2]))
x = d[0]["decisionVector"] if isinstance(d, list) else d["x"]
n = P.N - 1
t, tof, pi = np.array(x[:n]), np.array(x[n:2 * n]), np.array(x[2 * n:]).astype(int)
r1, vd = P.eph.rv(pi[:-1], t); r2, va = P.eph.rv(pi[1:], t + tof)
dk = astro.pykep_min_dv(r1, r2, tof * DAY2SEC, vd, va)
dm = astro.lambert_min_dv(r1, r2, tof * DAY2SEC, vd, va)
exc = int((dk > P.p["dv_max"]).sum())
ok = exc <= P.p["n_exc"] and dk.max() <= P.p["dv_exc"] and sorted(pi.tolist()) == list(range(P.N)) \
     and np.all(t[1:] >= t[:-1] + tof[:-1] - 1e-9)
print(f"f={t[-1] + tof[-1]:.4f}  pykep C++: max dV normal={dk[dk <= P.p['dv_max']].max():.4f}  "
      f"exceptions={exc}/{P.p['n_exc']}  max dV={dk.max():.3f}  |pykep-numpy|max={np.abs(dk - dm).max():.1e}  "
      f"-> {'VALID' if ok else 'JO VALID'}")
