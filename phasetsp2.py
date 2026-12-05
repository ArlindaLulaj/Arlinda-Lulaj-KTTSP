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
ITERS = int(float(sys.argv[4])); SEEDS = int(sys.argv[5]); XS = sys.argv[6].split(','); SAMPLES = [a for a in sys.argv[7:] if not a.startswith('part=')]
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

lib = ctypes.CDLL('./libsaphase2.so')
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



# ---------- exceptional-leg surrogate ----------
IEX = np.arange(0, 70, 10.0); NDX = 18
fx = []
for f in XS:
    inst = '/home/claude/KTTSP_Arlinda/problems/' + ('medium' if '_m' in f else 'hard') + '.kttsp'
    inc, u0, nn = cache.get(inst) or (lambda Q: (np.degrees(Q.elements[:, 2]), Q.elements[:, 4] + Q.elements[:, 5], Q.eph.n * DAY2SEC))(Problem(inst))
    for i, j, t, y in json.load(open(f)):
        fx.append((abs(inc[j] - inc[i]), np.degrees(np.angle(np.exp(1j * (u0[j] - u0[i] + (nn[j] - nn[i]) * t)))), y))
fx = np.array(fx); GX = np.full((len(IEX) - 1, NDX), 99.0)
for bi in range(len(IEX) - 1):
    m = (fx[:, 0] >= IEX[bi]) & (fx[:, 0] < IEX[bi + 1])
    for b in range(NDX):
        mm = m & (fx[:, 1] >= -180 + 20 * b) & (fx[:, 1] < -160 + 20 * b)
        if mm.sum() >= 3: GX[bi, b] = np.median(fx[mm, 2])
GXc, IEXc = arr(GX.ravel()), arr(IEX)

def set_exc(k):
    lib.set_exc(k, NDX, len(IEX) - 1, GXc.ctypes.data_as(dp), IEXc.ctypes.data_as(dp))

def gtab(Gt, edges, nd, di, dl):
    bi = np.searchsorted(edges, di, side='right') - 1
    if bi < 0 or bi >= len(edges) - 1: return 99.0
    x = (dl + 180) / (360 / nd) - 0.5; b0 = int(np.floor(x)); w = x - b0
    return (1 - w) * Gt[bi, b0 % nd] + w * Gt[bi, (b0 + 1) % nd]

def exc_position(nodes, t0):
    """replicate the 2-state surrogate evaluation and backtrack the leg where the exception is used"""
    a, b, src = t0, 1e9, []
    for k in range(len(nodes) - 1):
        p, q = nodes[k], nodes[k + 1]
        lg = lambda t, G_, e_, nd_: gtab(G_, e_, nd_, abs(INC[q] - INC[p]), np.degrees(np.angle(np.exp(1j * (U0[q] - U0[p] + (NN[q] - NN[p]) * t)))))
        na = a + lg(a, G, IE, ND)
        nb1 = b + lg(b, G, IE, ND); nb2 = a + lg(a, GX, IEX, NDX)
        src.append(nb2 < nb1); a, b = na, min(nb1, nb2)
    # backtrack: last k where the 'used' state came from the switch
    ks = [k for k in range(len(src)) if src[k]]
    # walk backwards: state used at end; the switch is the last k such that src[k] True and from there on b continued
    k_sw = None
    for k in range(len(src) - 1, -1, -1):
        if src[k]: k_sw = k; break
    return k_sw, b, a


# ---------- solution ----------
x = d["x"]; route = [int(v) for v in x[2 * n:]]; dep = list(x[:n]); tof = list(x[n:2 * n])
dv = list(P.dv(route[:-1], route[1:], dep, tof))
high = E[:, 0] > 1e7
exc_legs = [k for k in range(n) if dv[k] > P.p["dv_max"]]
shell = [k for k in exc_legs if high[route[k]] != high[route[k + 1]]]
spare = [k for k in exc_legs if k not in shell]
print("shell-change legs", shell, "spare", spare)
R = Router(P); R.max_level = 2
arrv = lambda: np.r_[0.0, np.array(dep) + np.array(tof)]

def retime(rt, exc_pairs, p, e, t):
    D, F, V = [], [], []
    for k in range(p, e):
        thr = P.p["dv_exc"] if (rt[k], rt[k + 1]) in exc_pairs else P.p["dv_max"]
        r = R.earliest(rt[k], rt[k + 1], t, thr)
        if r is None:
            R.max_level = 3; r = R.earliest(rt[k], rt[k + 1], t, thr); R.max_level = 2
        if r is None:
            print(f"      leg {k} {rt[k]}->{rt[k+1]} inc {INC[rt[k]]:.1f}->{INC[rt[k+1]]:.1f} thr {thr} infeasible"); return None
        D.append(r[0]); F.append(r[1]); V.append(r[2]); t = r[0] + r[1]
    return t, D, F, V

bounds = [-1] + shell + [n]
parts = [(bounds[i] + 1, bounds[i + 1]) for i in range(len(bounds) - 1)]
parts = [(a, b) for a, b in parts if high[route[a:b + 1]].mean() > 0.9 and b - a > 10]
print("high parts", parts, flush=True)
A = arrv(); f0 = A[-1]; T0 = time.time()
shell_pairs = {(route[k], route[k + 1]) for k in shell}
best_f = f0

def run_sa(nodes, t0, k):
    set_exc(k); best = None
    for seed in range(SEEDS):
        fs, o = surrogate(nodes, t0, None, ITERS, seed)
        if best is None or fs < best[0]: best = (fs, [int(nodes[i]) for i in o])
    return best

for pe in range(len(parts)):                      # part that gets the spare exception
    rt = list(route); pairs = set(shell_pairs); t = 0.0
    for pi, (a, b) in enumerate(parts):
        # surrogate start time: use current arrival (approximation)
        fs, newn = run_sa(np.array(rt[a:b + 1]), A[a], 1 if pi == pe else 0)
        rt[a:b + 1] = newn
        if pi == pe:
            k_sw, _, _ = exc_position(newn, A[a])
            if k_sw is not None: pairs.add((rt[a + k_sw], rt[a + k_sw + 1]))
        print(f"spare in part {pe}: part {a}-{b} surrogate {fs - A[a]:.2f} (k={1 if pi==pe else 0})  [{time.time()-T0:.0f}s]", flush=True)
    r1 = retime(rt, pairs, 0, n, 0.0)
    if r1 is None: print("   infeasible exact"); continue
    print(f"   exact full retime: f = {r1[0]:.3f} (best {best_f:.3f})", flush=True)
    json.dump(dict(x=to_x(dict(route=rt, dep=r1[1], tof=r1[2])), f=r1[0]), open(OUT.replace(".json", f"_opt{pe}.json"), "w"))
    if r1[0] < best_f - 1e-6:
        best_f = r1[0]
        json.dump(dict(x=to_x(dict(route=rt, dep=r1[1], tof=r1[2])), f=r1[0]), open(OUT, "w"))
        print("   SAVED", flush=True)
print(f"done {f0:.3f} -> {best_f:.3f}")
