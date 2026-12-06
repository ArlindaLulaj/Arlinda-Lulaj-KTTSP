"""Greedy with a 2-step look-ahead.

At every step: evaluate the K candidates (earliest arrival), keep the M best, and for each of them also
evaluate the best follow-up among K2 candidates. Pick the first step whose 2-step arrival is earliest.
"""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from solver import Router, clusters


def make_cands(P, incl, cur, t, rem, K, w):
    lo = incl[rem[0]]
    D = solver.DLOW if P.elements[rem[0], 0] < 1e7 else solver.DHIGH
    allowed = np.array([k for k in rem if incl[k] <= lo + D])
    if len(allowed) > K:
        r0, _ = P.eph.rv(cur, t)
        rj, _ = P.eph.rv(allowed, np.full(len(allowed), t))
        cosang = (rj @ r0) / np.linalg.norm(rj, axis=1) / np.linalg.norm(r0)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        proxy = ang + w * np.abs(incl[allowed] - incl[cur])
        allowed = allowed[np.argsort(proxy)[:K]]
    return list(allowed)


def greedy_la(P, K=6, M=3, K2=4, start=None, reverse=False, split=90.0, w=10.0, log=False):
    R = Router(P)
    sweeps, _ = clusters(P, split)
    incl = np.degrees(P.elements[:, 2])
    if reverse:
        incl = -incl
        sweeps = [s[::-1] for s in sweeps[::-1]]
    thr_n, thr_e = P.p["dv_max"], P.p["dv_exc"]
    route, deps, tofs, dvs = [], [], [], []
    t = P.p["t0"]
    cur = sweeps[0][0] if start is None else start
    route.append(cur); visited = {cur}
    t_start = time.time()
    for si, sw in enumerate(sweeps):
        rem = [k for k in sw if k not in visited]
        first = True
        while rem:
            thr = thr_e if (first and si > 0) else thr_n
            cand = make_cands(P, incl, cur, t, rem, K, w)
            step1 = []
            for j in cand:
                r = R.earliest(cur, j, t, thr)
                if r is not None:
                    step1.append((r[0] + r[1], j, r))
            if not step1:
                for j in rem:
                    r = R.earliest(cur, j, t, thr)
                    if r is not None:
                        step1 = [(r[0] + r[1], j, r)]; break
            if not step1:
                raise RuntimeError(f"stuck at {cur}")
            step1.sort(key=lambda z: z[0])
            best_score, best = np.inf, None
            for a1, j, r in step1[:M]:
                rem2 = [k for k in rem if k != j]
                if not rem2:
                    score = a1
                else:
                    c2 = make_cands(P, incl, j, a1, rem2, K2, w)
                    score = np.inf
                    for k in c2:
                        r2 = R.earliest(j, k, a1, thr_n, best_known=min(score, best_score))
                        if r2 is not None:
                            score = min(score, r2[0] + r2[1])
                    if not np.isfinite(score):      # dead end after j -> heavy penalty, still usable
                        score = a1 + 1e3
                if score < best_score:
                    best_score, best = score, (j, r)
            j, (td, tf, dv) = best
            deps.append(td); tofs.append(tf); dvs.append(dv); route.append(j)
            visited.add(j); rem.remove(j)
            t = td + tf; cur = j; first = False
            if log and len(route) % 50 == 0:
                print(f"  {len(route)}/{P.N} t={t:.2f} ({time.time()-t_start:.0f}s)", flush=True)
    return dict(route=route, dep=deps, tof=tofs, dv=dvs, f=t, calls=R.calls)


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    if 'DH' in params: solver.DHIGH = params.pop('DH')
    if 'DL' in params: solver.DLOW = params.pop('DL')
    P = Problem(path)
    t0 = time.time()
    sol = greedy_la(P, log=True, **params)
    print(f"f = {sol['f']:.3f} d, exc = {sum(d > P.p['dv_max'] for d in sol['dv'])}, {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(x=solver.to_x(sol), f=sol["f"], params=params), open(out, "w"))
