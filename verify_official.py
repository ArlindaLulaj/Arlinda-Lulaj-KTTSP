"""
Verifikim me kodin ZYRTAR të ESA-s (pykep 2.x).

Përdorimi:
    pip install "pykep<3" numpy matplotlib
    # vendose utils_users.py (nga github.com/ESA/spoc4, "Challenge 2 ...") në të njëjtin folder
    python verify_official.py easy.kttsp   submission_small.json
    python verify_official.py medium.kttsp submission_medium.json
    python verify_official.py hard.kttsp   submission_large.json
"""
import json, sys
import numpy as np
from utils_users import TomatoProblem

prob = TomatoProblem(sys.argv[1])
d = json.load(open(sys.argv[2]))
x = d[0]["decisionVector"] if isinstance(d, list) else d["x"]

# parametrat nga rreshti "p" i skedarit
hdr = [l.split() for l in open(sys.argv[1]) if l.startswith("p ")][0]
dv_max, dv_exc, n_exc_allowed = float(hdr[5]), float(hdr[6]), int(float(hdr[7]))

N = prob.n_tomatoes; n = N - 1
t, tof, pi = np.array(x[:n]), np.array(x[n:2 * n]), np.array(x[2 * n:]).astype(int)
assert len(x) == 3 * N - 2
assert sorted(pi.tolist()) == list(range(N)), "pi nuk eshte permutacion"
assert np.all(t[1:] >= t[:-1] + tof[:-1] - 1e-9), "nisje para arritjes"

dv = np.array([prob.compute_transfer(pi[k], pi[k + 1], t[k], tof[k]) for k in range(n)])
n_exc = int((dv > dv_max).sum())
print(f"f = {t[-1] + tof[-1]:.4f} dite")
print(f"max dV (normal) = {dv[dv <= dv_max].max():.3f} m/s,  manovra speciale = {n_exc} (lejohen {n_exc_allowed})")
print(f"max dV total = {dv.max():.3f} m/s (kufiri special {dv_exc})")
ok = n_exc <= n_exc_allowed and dv.max() <= dv_exc
print("VALID" if ok else "JO VALID")
