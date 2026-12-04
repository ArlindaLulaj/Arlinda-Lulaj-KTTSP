"""Iterated Local Search on the visiting order.

Repeat: pick a random window (same shell, no exceptional leg inside), PERTURB it (random block shuffle /
reversal / double-bridge), REPAIR the window with the exact Balas-Simonetti DP (k=5, first tomato fixed,
start time = current arrival), re-time the rest of the route (FIFO-optimal), ACCEPT if the mission ends earlier.
"""
import json, sys, time
import numpy as np
from astro import Problem
import solver
from solver import Router
from improve import retime
import bsdp


def load(P, path):
    x = json.load(open(path))["x"]; n = P.N - 1
    return dict(route=[int(v) for v in x[2 * n:]], dep=list(x[:n]), tof=list(x[n:2 * n]), f=x[n - 1] + x[2 * n - 1])


class ILS:
    def __init__(self, P, sol, seed=0, k=5, lim_high=9.0, lim_low=4.5):
        self.P, self.k = P, k
        self.rng = np.random.default_rng(seed)
        self.low = P.elements[:, 0] < 1e7
        self.inc = np.degrees(P.elements[:, 2])
        self.lim_high, self.lim_low = lim_high, lim_low
        self.R = Router(P)
        self.set(sol)

    def set(self, sol):
        self.route, self.dep, self.tof = list(sol["route"]), list(sol["dep"]), list(sol["tof"])
        self.f = self.dep[-1] + self.tof[-1]
        dv = self.P.dv(self.route[:-1], self.route[1:], self.dep, self.tof)
        self.exc_pairs = {(self.route[i], self.route[i + 1]) for i in range(len(dv)) if dv[i] > self.P.p["dv_max"]}

    def arr(self, i):
        return self.P.p["t0"] if i == 0 else self.dep[i - 1] + self.tof[i - 1]

    def ok(self, u, v):
        if self.low[u] != self.low[v]:
            return False
        return abs(self.inc[u] - self.inc[v]) <= (self.lim_low if self.low[u] else self.lim_high)

    def excset(self, r):
        return {i for i in range(len(r) - 1) if (r[i], r[i + 1]) in self.exc_pairs}

    def pick_window(self, L):
        n = len(self.route)
        for _ in range(50):
            a = int(self.rng.integers(1, n - L))
            b = a + L - 1
            seg = self.route[a - 1:b + 1]
            if all(self.low[s] == self.low[seg[0]] for s in seg) and \
               not any((seg[i], seg[i + 1]) in self.exc_pairs for i in range(len(seg) - 1)):
                return a, b
        return None

    def perturb(self, seg):
        seg = list(seg); m = len(seg)
        kind = self.rng.integers(3)
        if kind == 0:                                     # reverse a random block
            i, j = sorted(self.rng.choice(m, 2, replace=False)); seg[i:j + 1] = seg[i:j + 1][::-1]
        elif kind == 1:                                   # double bridge: A B C D -> A C B D
            i, j, l = sorted(self.rng.choice(np.arange(1, m), 3, replace=False))
            seg = seg[:i] + seg[j:l] + seg[i:j] + seg[l:]
        else:                                             # shuffle a small block
            i = int(self.rng.integers(0, m - 3)); w = int(self.rng.integers(3, min(6, m - i) + 1))
            blk = seg[i:i + w]; self.rng.shuffle(blk); seg[i:i + w] = blk
        return seg

    def step(self, L):
        w = self.pick_window(L)
        if w is None:
            return False
        a, b = w
        new_seg = self.perturb(self.route[a:b + 1])
        sub = [self.route[a - 1]] + new_seg
        # time the perturbed window greedily (gives the DP its base legs)
        t = self.arr(a - 1); dep, tof = [], []
        for i in range(len(sub) - 1):
            if not self.ok(sub[i], sub[i + 1]):
                return False
            r = self.R.earliest(sub[i], sub[i + 1], t, self.P.p["dv_max"])
            if r is None:
                return False
            dep.append(r[0]); tof.append(r[1]); t = r[0] + r[1]
        # exact repair of the window
        d = bsdp.bsdp(self.P, sub, dep, tof, k=self.k, log=False, t_start=self.arr(a - 1), fix_first=True)
        new = self.route[:a - 1] + d["route"] + self.route[b + 1:]
        pre = (self.dep[:a - 1], self.tof[:a - 1], [0] * (a - 1))
        # legs inside the window from the DP, then FIFO re-timing of the rest
        s = retime(self.P, new, self.excset(new), prefix=(pre[0] + d["dep"], pre[1] + d["tof"], pre[2] + d["dv"]))
        if s is not None and s["f"] < self.f - 1e-6:
            gain = self.f - s["f"]
            self.route, self.dep, self.tof, self.f = s["route"], s["dep"], s["tof"], s["f"]
            return gain
        return False


if __name__ == "__main__":
    P = Problem(sys.argv[1]); out = sys.argv[3]
    budget = float(sys.argv[4]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    ils = ILS(P, load(P, sys.argv[2]), seed=seed)
    t0 = time.time(); it = acc = 0
    print(f"start f={ils.f:.3f}", flush=True)
    while time.time() - t0 < budget:
        it += 1
        L = int(ils.rng.integers(6, 15))
        try:
            g = ils.step(L)
        except Exception as e:
            g = False
        if g:
            acc += 1
            print(f"[{it}] accepted (L={L}) gain {g:.3f} -> f={ils.f:.3f} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(dict(x=solver.to_x(dict(route=ils.route, dep=ils.dep, tof=ils.tof)), f=ils.f), open(out, "w"))
        if it % 20 == 0:
            print(f"  it {it}, accepted {acc}, f={ils.f:.3f} ({time.time()-t0:.0f}s)", flush=True)
