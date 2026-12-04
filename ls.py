"""Local search on the visiting order (Or-opt relocations + short 2-opt reversals).

Because waiting is allowed, arriving earlier at a tomato never hurts the rest of the route. So a move
that changes positions s..e is accepted if, after re-timing legs s-1 .. e+L, we arrive at position e+L
(same tomato as before) strictly earlier. The old departures after that stay valid; a final guarded
re-timing pass then propagates the gained time to the end of the route.
"""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from solver import Router


class LS:
    def __init__(self, P, sol, W=4, L=1, PROP=12, MINGAIN=0.01):
        self.P, self.W, self.L, self.PROP, self.MINGAIN = P, W, L, PROP, MINGAIN
        self.R = Router(P)
        self.route = list(sol["route"]); self.dep = list(sol["dep"]); self.tof = list(sol["tof"])
        self.inc = np.degrees(P.elements[:, 2])
        self.low = P.elements[:, 0] < 1e7
        dv = P.dv(self.route[:-1], self.route[1:], self.dep, self.tof)
        self.exc_pairs = {(self.route[k], self.route[k + 1]) for k in range(len(dv))
                          if dv[k] > P.p["dv_max"] and self.low[self.route[k]] == self.low[self.route[k + 1]]}

    def arr(self, k):
        return self.P.p["t0"] if k == 0 else self.dep[k - 1] + self.tof[k - 1]

    def thr(self, u, v):
        if self.low[u] != self.low[v] or (u, v) in self.exc_pairs:
            return self.P.p["dv_exc"]
        return self.P.p["dv_max"]

    def pair_ok(self, u, v):
        if self.low[u] != self.low[v]:
            return True
        lim = 4.5 if self.low[u] else 9.0
        return abs(self.inc[u] - self.inc[v]) <= lim

    def eval_route(self, new, s, e):
        """new: candidate full route identical outside [s, e]. Re-time legs s-1 .. min(e+L, end)."""
        n = len(new)
        last = min(e + self.L, n - 1)
        for k in range(max(s - 1, 0), last):
            if not self.pair_ok(new[k], new[k + 1]):
                return None
        t = self.arr(max(s - 1, 0))
        legs = []
        target = self.arr(last)
        for k in range(max(s - 1, 0), last):
            bk = target if k == last - 1 else np.inf
            r = self.R.earliest(new[k], new[k + 1], t, self.thr(new[k], new[k + 1]), best_known=bk)
            if r is None:
                return None
            legs.append(r); t = r[0] + r[1]
        if t >= target - 1e-4:
            return None
        # propagate: does the gain survive the next PROP legs (or to the end)?
        # (an earlier arrival is often absorbed by waiting for the next good departure window)
        k = last
        t_new = t
        old_k = target
        extra = []
        while k < n - 1 and k < last + self.PROP:
            old_next = self.dep[k] + self.tof[k]        # old arrival at k+1 (same tomatoes beyond e)
            r = self.R.earliest(new[k], new[k + 1], t_new, self.thr(new[k], new[k + 1]),
                                best_known=old_next - 1e-4)
            if r is None:
                return None                              # gain vanished
            extra.append(r); t_new = r[0] + r[1]; old_k = old_next; k += 1
        gain = old_k - t_new
        if gain < self.MINGAIN:
            return None
        return t_new, legs + extra, max(s - 1, 0), gain

    def commit(self, new, legs, k0):
        self.route = new
        for i, (td, tf, _) in enumerate(legs):
            self.dep[k0 + i] = td; self.tof[k0 + i] = tf

    def segments_ok(self, i, j):
        """positions i..j must be in one same-shell run (no shell change / exception crossing)."""
        sh = self.low[self.route[i]]
        return all(self.low[self.route[k]] == sh for k in range(min(i, j), max(i, j) + 1))

    def try_position(self, i):
        n = len(self.route)
        best = None
        moves = []
        for j in range(max(1, i - self.W), min(n - 1, i + self.W) + 1):   # relocate i -> j
            if j != i and self.segments_ok(i, j):
                moves.append(("rel", j))
        for j in range(i + 2, min(n - 1, i + self.W) + 1):               # reverse i..j
            if self.segments_ok(i, j):
                moves.append(("rev", j))
        for kind, j in moves:
            new = list(self.route)
            if kind == "rel":
                x = new.pop(i); new.insert(j, x); s, e = min(i, j), max(i, j)
            else:
                new[i:j + 1] = new[i:j + 1][::-1]; s, e = i, j
            r = self.eval_route(new, s, e)
            if r is not None:
                gain = r[3]
                if best is None or gain > best[0]:
                    best = (gain, new, r[1], r[2])
        if best:
            self.commit(best[1], best[2], best[3])
            return best[0]
        return 0.0

    def retime_guarded(self):
        """Earliest-arrival re-timing of the whole route, never worse than the current legs."""
        t = self.P.p["t0"]
        for k in range(len(self.route) - 1):
            u, v = self.route[k], self.route[k + 1]
            old_arr = self.dep[k] + self.tof[k]
            r = self.R.earliest(u, v, t, self.thr(u, v), best_known=old_arr - 1e-9)
            if r is not None and r[0] + r[1] < old_arr:
                self.dep[k], self.tof[k] = r[0], r[1]
            # else keep old leg (valid because old departure >= old arrival >= t)
            t = self.dep[k] + self.tof[k]
        return t

    def f(self):
        return self.dep[-1] + self.tof[-1]

    def sol(self):
        dv = list(self.P.dv(self.route[:-1], self.route[1:], self.dep, self.tof))
        return dict(route=self.route, dep=self.dep, tof=self.tof, dv=dv, f=self.f())


def load(P, path):
    d = json.load(open(path)); x = d["x"]; n = P.N - 1
    return dict(dep=list(x[:n]), tof=list(x[n:2 * n]), route=[int(v) for v in x[2 * n:]])


if __name__ == "__main__":
    P = Problem(sys.argv[1]); out = sys.argv[3]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 3600
    W = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    PROP = int(sys.argv[6]) if len(sys.argv) > 6 else 12
    ls = LS(P, load(P, sys.argv[2]), W=W, PROP=PROP)
    t0 = time.time()
    print(f"start f={ls.f():.3f}", flush=True)
    rounds = 0
    while time.time() - t0 < budget:
        rounds += 1
        n = len(ls.route)
        legdur = np.array([ls.arr(k + 1) - ls.arr(k) for k in range(n - 1)])
        order = np.argsort(-legdur)              # slowest legs first
        tot = 0.0
        for c, k in enumerate(order):
            if time.time() - t0 > budget:
                break
            for i in (k, k + 1):
                if 1 <= i < n:
                    tot += ls.try_position(i)
            if c % 20 == 0:
                print(f"  r{rounds} {c}/{len(order)} local gain so far {tot:.2f} d ({time.time()-t0:.0f}s)", flush=True)
        f = ls.retime_guarded()
        print(f"round {rounds}: local gain {tot:.2f} d, f after retime = {f:.3f} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(dict(x=solver.to_x(ls.sol()), f=ls.f()), open(out, "w"))
        if tot < 1e-3:
            break
