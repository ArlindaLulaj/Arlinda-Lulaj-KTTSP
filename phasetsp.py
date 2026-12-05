"""Phase-surrogate simulated annealing for the high-shell segments.

1. Surrogate: leg duration ~ G(|di|, delta), delta = relative argument of latitude at departure
   (exact Kepler phases), fitted as a median table from exact earliest-arrival samples.
2. For each high segment (fixed endpoints = exceptional manoeuvres) run SA (C++) on the surrogate.
3. Retime the new order EXACTLY (Lambert, fixed exceptional pairs); keep it only if the segment end
   is reached earlier (FIFO => the rest of the route can only gain).

usage: python phasetsp.py instance in.json out.json iters seeds [samples...]
"""
import ctypes, json, sys, time
import numpy as np
from astro import Problem, DAY2SEC
from solver import Router, to_x

P = Problem(sys.argv[1]); d = json.load(open(sys.argv[2])); OUT = sys.argv[3]
ITERS = int(float(sys.argv[4])); SEEDS = int(sys.argv[5]); SAMPLES = sys.argv[6:]
E = P.elements; n = P.N - 1
INC = np.degrees(E[:, 2]); U0 = E[:, 4] + E[:, 5]; NN = P.eph.n * DAY2SEC
IE = np.array([0, 1, 2.5, 4, 6, 8, 10.5]); ND = 180

# ---------- surrogate table ----------
S = []
for f in SAMPLES:
    for i, j, t, y in json.load(open(f)):
        S.append((i, j, t, y, f))
Pf = {f: Problem(sys.argv[1]) if f == SAMPLES[0] else None for f in SAMPLES}
rows = []
for i, j, t, y, f in S:
    # samples of another instance: recompute features with that instance's elements
    rows.append((i, j, t, y, f))
feat = []
cache = {}
for i, j, t, y, f in rows:
    inst = '/home/claude/KTTSP_Arlinda/problems/' + ('medium' if 'samp_m' in f else 'hard') + '.kttsp'
    if inst not in cache:
        Q = Problem(inst); cache[inst] = (np.degrees(Q.elements[:, 2]), Q.elements[:, 4] + Q.elements[:, 5], Q.eph.n * DAY2SEC)
    inc, u0, nn = cache[inst]
    dl = np.degrees(np.angle(np.exp(1j * (u0[j] - u0[i] + (nn[j] - nn[i]) * t))))
    feat.append((abs(inc[j] - inc[i]), dl, y))
feat = np.array(feat)
G = np.full((len(IE) - 1, ND), np.nan)
for bi in range(len(IE) - 1):
    m = (feat[:, 0] >= IE[bi]) & (feat[:, 0] < IE[bi + 1])
    for b in range(ND):
        lo = -180 + b * 2
        mm = m & (feat[:, 1] >= lo) & (feat[:, 1] < lo + 2)
        if mm.sum() >= 3:
            G[bi, b] = np.median(feat[mm, 2])
    # fill holes circularly from neighbours
    row = G[bi]
    for _ in range(ND):
        nanm = np.isnan(row)
        if not nanm.any(): break
        row[nanm] = np.nanmean(np.vstack([np.roll(row, 1), np.roll(row, -1)]), 0)[nanm]
G = np.where(np.isnan(G), 8.0, np.minimum(G, 8.0))
print("surrogate table (days), rows=di bins, every 30 deg:")
for bi in range(len(IE) - 1):
    print(f"  di {IE[bi]:>3}-{IE[bi+1]:<3}", " ".join(f"{v:5.2f}" for v in G[bi, ::6]))

lib = ctypes.CDLL('./libsaphase.so')
dp = ctypes.POINTER(ctypes.c_double); ip = ctypes.POINTER(ctypes.c_int)
lib.sa.restype = ctypes.c_double; lib.pathcost.restype = ctypes.c_double
arr = lambda a: np.ascontiguousarray(a, dtype=np.float64)
Gc, IEc = arr(G.ravel()), arr(IE)


def surrogate(nodes, t0, order=None, iters=0, seed=0, T0=0.3, T1=0.002, maxrev=30):
    u0, nn, inc = arr(U0[nodes]), arr(NN[nodes]), arr(INC[nodes])
    o = np.ascontiguousarray(np.arange(len(nodes)) if order is None else order, dtype=np.int32)
    args = [len(nodes), u0.ctypes.data_as(dp), nn.ctypes.data_as(dp), inc.ctypes.data_as(dp), ND, len(IE) - 1,
            Gc.ctypes.data_as(dp), IEc.ctypes.data_as(dp), ctypes.c_double(t0), o.ctypes.data_as(ip)]
    if iters == 0:
        return lib.pathcost(*args), o
    f = lib.sa(*args, ctypes.c_long(iters), ctypes.c_double(T0), ctypes.c_double(T1), seed, maxrev)
    return f, o


# ---------- solution ----------
x = d["x"]; route = [int(v) for v in x[2 * n:]]; dep = list(x[:n]); tof = list(x[n:2 * n])
dv = list(P.dv(route[:-1], route[1:], dep, tof))
EXC = {(route[k], route[k + 1]) for k in range(n) if dv[k] > P.p["dv_max"]}
R = Router(P); R.max_level = 2
arrv = lambda: np.r_[0.0, np.array(dep) + np.array(tof)]


def retime(rt, p, e, t, cap):
    D, F, V = [], [], []
    for k in range(p, e):
        thr = P.p["dv_exc"] if (rt[k], rt[k + 1]) in EXC else P.p["dv_max"]
        r = R.earliest(rt[k], rt[k + 1], t, thr, best_known=cap if k == e - 1 else np.inf)
        if r is None: return None
        D.append(r[0]); F.append(r[1]); V.append(r[2]); t = r[0] + r[1]
    return (t, D, F, V) if t < cap - 1e-6 else None


exc_pos = sorted(k for k in range(n) if dv[k] > P.p["dv_max"])
bounds = [-1] + exc_pos + [n]
segs = [(bounds[i] + 1, bounds[i + 1]) for i in range(len(bounds) - 1)]
high = E[:, 0] > 1e7
segs = [(a, b) for a, b in segs if b - a > 10 and high[route[a:b + 1]].mean() > 0.9]
f0 = arrv()[-1]; T0 = time.time()
print(f"f = {f0:.3f}; high segments: {segs}", flush=True)
for a, b in segs:
    A = arrv(); nodes = np.array(route[a:b + 1])
    s_cur, _ = surrogate(nodes, A[a])
    print(f"seg {a}-{b}: exact {A[b]-A[a]:.2f} d, surrogate {s_cur - A[a]:.2f} d", flush=True)
    best = None
    for seed in range(SEEDS if ITERS>0 else 0):
        fs, o = surrogate(nodes, A[a], None, ITERS, seed)
        print(f"   SA seed {seed}: surrogate {fs - A[a]:.2f} d  [{time.time()-T0:.0f}s]", flush=True)
        if best is None or fs < best[0]: best = (fs, o.copy())
    if best is None: continue
    new_nodes = [int(nodes[i]) for i in best[1]]
    rt = route[:a] + new_nodes + route[b + 1:]
    res = retime(rt, a, b, A[a], np.inf)
    if res is None:
        print("   exact retime infeasible"); continue
    print(f"   exact retime of SA order: {res[0]-A[a]:.2f} d (was {A[b]-A[a]:.2f})", flush=True)
    if res[0] < A[b] - 1e-6:
        route = rt; dep[a:b], tof[a:b], dv[a:b] = res[1], res[2], res[3]
        tail = retime(route, b, n, res[0], np.inf)
        dep[b:], tof[b:], dv[b:] = tail[1], tail[2], tail[3]
        print(f"   ACCEPTED -> f = {arrv()[-1]:.3f}", flush=True)
        json.dump(dict(x=to_x(dict(route=route, dep=dep, tof=tof)), f=arrv()[-1]), open(OUT, "w"))
print(f"done: {f0:.3f} -> {arrv()[-1]:.3f}  ({time.time()-T0:.0f}s)")
