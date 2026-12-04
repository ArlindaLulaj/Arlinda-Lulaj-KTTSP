"""Check a KTTSP solution x against all constraints (uses the numpy Lambert from astro.py)."""
import json, sys
import numpy as np
from astro import Problem


def check(P, x, tol=0.0):
    N = P.N
    p = P.p
    assert len(x) == 3 * N - 2, f"length {len(x)} != {3*N-2}"
    n = N - 1
    t, tof, pi = np.array(x[:n]), np.array(x[n:2 * n]), np.array(x[2 * n:]).astype(int)
    errs = []
    if sorted(pi.tolist()) != list(range(N)):
        errs.append("pi is not a permutation of 0..N-1")
    if t[0] < p["t0"]:
        errs.append("first departure before t0")
    if (tof < max(p["min_tof"], 0.01) - 1e-12).any():
        errs.append("tof below minimum")
    gaps = t[1:] - (t[:-1] + tof[:-1])
    if (gaps < -1e-9).any():
        errs.append(f"departure before arrival at legs {np.where(gaps < -1e-9)[0].tolist()}")
    dv = P.dv(pi[:-1], pi[1:], t, tof)
    n_exc = int((dv > p["dv_max"] - tol).sum())
    if n_exc > p["n_exc"]:
        errs.append(f"{n_exc} legs above dv_max (allowed {p['n_exc']})")
    if (dv > p["dv_exc"] - tol).any():
        errs.append(f"legs above exception limit: {np.where(dv > p['dv_exc'] - tol)[0].tolist()}")
    f = t[-1] + tof[-1]
    if f > p["t_max"]:
        errs.append(f"f={f} > t_max={p['t_max']}")
    return dict(ok=not errs, errors=errs, f=float(f), n_exc=n_exc,
                max_dv_normal=float(dv[dv <= p["dv_max"]].max()), dv=dv)


if __name__ == "__main__":
    P = Problem(sys.argv[1])
    x = json.load(open(sys.argv[2]))["x"]
    r = check(P, x)
    print(f"ok={r['ok']}  f={r['f']:.4f} d  exceptions={r['n_exc']}  max normal dv={r['max_dv_normal']:.3f}  errors={r['errors']}")
