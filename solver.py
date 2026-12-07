"""
KTTSP heuristic solver.

Route skeleton (exploits the instance structure):
  low shell (a~3.74e6 m) has 3 planes: i~0, ~90, ~180 deg
  high shell (a~1.5e7 m) has the same 3 planes + a "ladder" of planes in between
  changing shell costs ~515 m/s  -> needs one of the E exceptional manoeuvres

  S1: low  i~0   (sweep by inclination)
  S2: high i<=90 (sweep up the ladder)            <- exception on entry
  S3: low  i~90                                    <- exception on entry
  S4: high i>90  (sweep up the ladder to 180)      <- exception on entry
  S5: low  i~180                                   <- exception on entry
  => 4 exceptions, 1 spare.

Inside each sweep we go greedily: from the current tomato look at the next K unvisited tomatoes
(in inclination order) and take the one we can reach the earliest (earliest-arrival Lambert search).
"""
import numpy as np, json, sys, time
from astro import Problem, DAY2SEC

import os
MARGIN = float(os.environ.get("KTTSP_MARGIN", "0.5"))  # m/s safety margin w.r.t. the official pykep evaluation
MIN_TOF = 0.01      # days (the stricter of the website / github instance headers)
RES = 1.0                # grid resolution multiplier
FULL = True              # search all departures up to the best arrival (not only the first window)
DHIGH, DLOW = 5.0, 2.5   # max inclination look-ahead (deg) in the high / low shell


class Router:
    def __init__(self, P):
        self.P = P
        self.T = P.eph.period_days
        self.calls = 0
        self.res = RES
        self.full = FULL
        self.max_level = 3

    def earliest(self, i, j, t_ready, thr, best_known=np.inf):
        """Earliest arrival at j leaving i not before t_ready, with dV <= thr. Returns (t_dep, tof, dv) or None."""
        Ti, Tj = self.T[i], self.T[j]
        Tb = max(Ti, Tj)
        for wd_f, tf_f in ((1.0, 3.0), (2.0, 8.0), (4.0, 20.0))[:self.max_level]:
            Wd, Tf = wd_f * Ti, tf_f * Tb
            nd = int(36 * wd_f * self.res)
            nf = int(60 * tf_f * self.res)
            td = t_ready + np.linspace(0, Wd, nd)
            tf = np.linspace(MIN_TOF, Tf, nf)
            TD, TF = np.meshgrid(td, tf, indexing="ij")
            A = TD + TF
            keep = A < best_known
            if not keep.any():
                return None
            d = np.full(A.shape, np.inf)
            d[keep] = self.P.dv(i, j, TD[keep], TF[keep])
            self.calls += keep.sum()
            ok = d <= thr - MARGIN
            if ok.any():
                k = np.argmin(np.where(ok, A, np.inf))
                t0, f0 = TD.flat[k], TF.flat[k]
                dt, df = td[1] - td[0], tf[1] - tf[0]
                if self.full:
                    # complete the search: every (dep, tof) with arrival earlier than the best found
                    Abest = t0 + f0
                    td2 = np.arange(t_ready, Abest - MIN_TOF, dt)
                    tf2 = np.arange(MIN_TOF, Abest - t_ready, df)
                    if len(td2) and len(tf2):
                        TD2, TF2 = np.meshgrid(td2, tf2, indexing="ij")
                        A2 = TD2 + TF2
                        m = (A2 < Abest) & ~((TD2 <= t_ready + Wd + 1e-12) & (TF2 <= Tf + 1e-12))
                        if m.any():
                            d2 = self.P.dv(i, j, TD2[m], TF2[m])
                            self.calls += m.sum()
                            ok2 = d2 <= thr - MARGIN
                            if ok2.any():
                                k2 = np.argmin(np.where(ok2, A2[m], np.inf))
                                t0, f0 = TD2[m][k2], TF2[m][k2]
                return self.refine(i, j, t_ready, thr, t0, f0, dt, df)
        return None

    def refine(self, i, j, t_ready, thr, t0, f0, dt, df):
        """Local zoom around the best grid point to shave off arrival time."""
        best = (t0, f0, self.P.dv(i, j, t0, f0)[()])
        for _ in range(3):
            td = np.clip(best[0] + np.linspace(-dt, dt, 9), t_ready, None)
            tf = np.clip(best[1] + np.linspace(-df, df, 9), MIN_TOF, None)
            TD, TF = np.meshgrid(td, tf, indexing="ij")
            d = self.P.dv(i, j, TD, TF)
            self.calls += d.size
            A = np.where(d <= thr - MARGIN, TD + TF, np.inf)
            k = np.argmin(A)
            if A.flat[k] < best[0] + best[1]:
                best = (TD.flat[k], TF.flat[k], d.flat[k])
            dt /= 4; df /= 4
        return best


def clusters(P, split=90.0):
    el = P.elements
    low = el[:, 0] < 1e7
    inc = np.degrees(el[:, 2])
    S1 = np.where(low & (inc < 45))[0]
    S2 = np.where(~low & (inc <= split))[0]
    S3 = np.where(low & (np.abs(inc - 90) < 45))[0]
    S4 = np.where(~low & (inc > split))[0]
    S5 = np.where(low & (inc > 135))[0]
    order = lambda s: s[np.argsort(inc[s])]
    # group id inside a sweep: the 3 main planes are one group each, every ladder rung its own group
    grp = np.round(inc, 6)
    for c in (0.0, 90.0, 180.0):
        grp = np.where(np.abs(inc - c) < 2.5, c, grp)
    return [order(s) for s in (S1, S2, S3, S4, S5)], grp


def greedy(P, K=5, start=None, log=True, reverse=False, split=90.0, w=10.0, alpha=0.0, rng=None):
    R = Router(P)
    sweeps, grp = clusters(P, split)
    incl = np.degrees(P.elements[:, 2])
    if reverse:                      # L180 -> high (180..90) -> L90 -> high (90..0) -> L0
        incl = -incl
        sweeps = [s[::-1] for s in sweeps[::-1]]
    thr_n, thr_e = P.p["dv_max"], P.p["dv_exc"]
    route, deps, tofs, dvs = [], [], [], []
    t = P.p["t0"]
    cur = sweeps[0][0] if start is None else start
    assert cur in set(sweeps[0])
    route.append(cur)
    visited = {cur}
    t_start = time.time()
    for si, sw in enumerate(sweeps):
        rem = [k for k in sw if k not in visited]
        first = True
        while rem:
            thr = thr_e if (first and si > 0) else thr_n
            # allowed: unvisited tomatoes within D degrees (plane-wise) of the lowest unvisited one
            # -> we can always come back to anything we skip
            lo = incl[rem[0]]
            D = DLOW if P.elements[rem[0], 0] < 1e7 else DHIGH
            allowed = np.array([k for k in rem if incl[k] <= lo + D])
            if len(allowed) > K:
                r0, _ = P.eph.rv(cur, t)
                rj, _ = P.eph.rv(allowed, np.full(len(allowed), t))
                cosang = (rj @ r0) / np.linalg.norm(rj, axis=1) / np.linalg.norm(r0)
                ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                proxy = ang + w * np.abs(incl[allowed] - incl[cur])
                allowed = allowed[np.argsort(proxy)[:K]]
            cand = list(allowed)
            best = None
            pool = []
            for j in cand:
                if alpha > 0:      # GRASP: keep every candidate, choose later at random among the near-best
                    r = R.earliest(cur, j, t, thr)
                    if r is not None:
                        pool.append((r[0] + r[1], j, r))
                    continue
                r = R.earliest(cur, j, t, thr, best_known=(best[1][0] + best[1][1]) if best else np.inf)
                if r is not None and (best is None or r[0] + r[1] < best[1][0] + best[1][1]):
                    best = (j, r)
            if alpha > 0 and pool:
                amin = min(p[0] for p in pool)
                rcl = [p for p in pool if p[0] <= amin + alpha]
                pick = rcl[rng.integers(len(rcl))]
                best = (pick[1], pick[2])
            if best is None:   # widen the candidate window
                for j in rem[K:]:
                    r = R.earliest(cur, j, t, thr)
                    if r is not None:
                        best = (j, r); break
            if best is None:
                raise RuntimeError(f"stuck at {cur} t={t:.2f}")
            j, (td, tf, dv) = best
            deps.append(td); tofs.append(tf); dvs.append(dv); route.append(j)
            visited.add(j); rem.remove(j)
            t = td + tf; cur = j; first = False
            if log:
                print(f"  {len(route)}/{P.N} -> {j} dv={dv:.1f} t={t:.2f} d  ({time.time()-t_start:.0f}s)", flush=True)
    return dict(route=route, dep=deps, tof=tofs, dv=dvs, f=t, calls=R.calls)


def to_x(sol):
    return list(map(float, sol["dep"])) + list(map(float, sol["tof"])) + [int(k) for k in sol["route"]]


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    rev = len(sys.argv) > 4 and sys.argv[4] == "rev"
    P = Problem(path)
    t0 = time.time()
    sol = greedy(P, K=K, reverse=rev, log=False)
    print(f"f = {sol['f']:.3f} days, exceptions used = {sum(d > P.p['dv_max'] for d in sol['dv'])}, "
          f"time {time.time()-t0:.0f}s, lambert evals {sol['calls']}")
    json.dump(dict(x=to_x(sol), f=sol["f"]), open(out, "w"))
