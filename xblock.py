"""Cross-segment relocation: move one tomato to a position in ANOTHER segment (across exceptional legs).
Candidates are ranked with the phase surrogate, then verified exactly (retime from the first change to the end).
usage: python xseg.py instance in.json out.json minutes topk samples...
"""
import json, sys, time
import numpy as np
from astro import Problem, DAY2SEC
from solver import Router, to_x

P = Problem(sys.argv[1]); d = json.load(open(sys.argv[2])); OUT = sys.argv[3]
BUDGET = float(sys.argv[4]) * 60; TOPK = int(sys.argv[5]); LMAX = int(sys.argv[6]); SAMPLES = sys.argv[7:]
E = P.elements; n = P.N - 1
INC = np.degrees(E[:, 2]); U0 = E[:, 4] + E[:, 5]; NN = P.eph.n * DAY2SEC; HIGH = E[:, 0] > 1e7
IE = np.array([0, 1, 2.5, 4, 6, 8, 10.5]); ND = 180
# ---- surrogate table (high shell) ----
feat = []
for f in SAMPLES:
    inst = '/home/claude/KTTSP_Arlinda/problems/' + ('medium' if 'samp_m' in f else 'hard') + '.kttsp'
    Q = Problem(inst); inc, u0, nn = np.degrees(Q.elements[:, 2]), Q.elements[:, 4] + Q.elements[:, 5], Q.eph.n * DAY2SEC
    for i, j, t, y in json.load(open(f)):
        feat.append((abs(inc[j] - inc[i]), np.degrees(np.angle(np.exp(1j * (u0[j] - u0[i] + (nn[j] - nn[i]) * t)))), y))
feat = np.array(feat); G = np.full((len(IE) - 1, ND), np.nan)
for bi in range(len(IE) - 1):
    m = (feat[:, 0] >= IE[bi]) & (feat[:, 0] < IE[bi + 1])
    for b in range(ND):
        mm = m & (feat[:, 1] >= -180 + 2 * b) & (feat[:, 1] < -178 + 2 * b)
        if mm.sum() >= 3: G[bi, b] = np.median(feat[mm, 2])
    row = G[bi]
    for _ in range(ND):
        nm = np.isnan(row)
        if not nm.any(): break
        with np.errstate(all='ignore'):
            row[nm] = np.nanmean(np.vstack([np.roll(row, 1), np.roll(row, -1)]), 0)[nm]
G = np.where(np.isnan(G), 8.0, np.minimum(G, 8.0))


def sur(p, q, t):
    if HIGH[p] != HIGH[q]: return 1.5 if abs(INC[q] - INC[p]) <= 20 else 99.0
    if not HIGH[p]:                                  # low shell: crude (same plane only)
        if abs(INC[q] - INC[p]) > 4: return 99.0
    di = abs(INC[q] - INC[p]); bi = np.searchsorted(IE, di, side='right') - 1
    if bi >= len(IE) - 1: return 99.0
    dl = np.degrees(np.angle(np.exp(1j * (U0[q] - U0[p] + (NN[q] - NN[p]) * t))))
    x = (dl + 180) / 2 - 0.5; b0 = int(np.floor(x)); w = x - b0
    return (1 - w) * G[bi, b0 % ND] + w * G[bi, (b0 + 1) % ND]


x = d["x"]; route = [int(v) for v in x[2 * n:]]; dep = list(x[:n]); tof = list(x[n:2 * n])
dv = list(P.dv(route[:-1], route[1:], dep, tof))
EXC0 = {(route[k], route[k + 1]) for k in range(n) if dv[k] > P.p["dv_max"]}
SPARE = {(a, b) for a, b in EXC0 if HIGH[a] == HIGH[b]}
def is_exc(a, b): return HIGH[a] != HIGH[b] or (a, b) in SPARE
EXC = None
R = Router(P); R.max_level = 2
arrv = lambda: np.r_[0.0, np.array(dep) + np.array(tof)]


def retime_from(rt, p, t, cap, chk=None, chk_t=None):
    D, F, V = [], [], []
    for k in range(p, n):
        if chk is not None and k == chk and t >= chk_t - 1e-6: return None
        thr = P.p["dv_exc"] if is_exc(rt[k], rt[k + 1]) else P.p["dv_max"]
        r = R.earliest(rt[k], rt[k + 1], t, thr)
        if r is None: return None
        D.append(r[0]); F.append(r[1]); V.append(r[2]); t = r[0] + r[1]
        if t > cap + 40: return None                  # hopeless
    return t, D, F, V


def seg_id():
    exc_pos = [k for k in range(n) if is_exc(route[k], route[k + 1])]
    s = np.zeros(n + 1, int)
    for k in exc_pos: s[k + 1:] += 1
    return s, set(exc_pos)


T0 = time.time(); f0 = arrv()[-1]; tried = set()
print(f"start f = {f0:.3f}", flush=True)
while time.time() - T0 < BUDGET:
    A = arrv(); sid, excp = seg_id(); cands = []
    for p in range(1, n):
      for L in range(1, LMAX + 1):
        e = p + L - 1                                     # block route[p..e]
        if e >= n: break
        blk = route[p:e + 1]
        if not all(HIGH[b] for b in blk): break
        if any(k in excp for k in range(p - 1, e + 1) if (route[k], route[k + 1]) in SPARE): break
        a, b = route[p - 1], route[e + 1]
        gain = (A[e + 1] - A[p - 1]) - sur(a, b, A[p - 1])
        for q in range(0, n):
            if p - 1 <= q <= e: continue
            v, w = route[q], route[q + 1]
            if (v, w) in SPARE: continue
            if sid[q] == sid[p] and abs(q - p) < 30: continue     # in-segment moves are segtsp's job
            for rev in (False, True):
                bb = blk[::-1] if rev else blk
                if min(abs(INC[v] - INC[bb[0]]), abs(INC[w] - INC[bb[-1]])) > 20: continue
                t1 = A[q] + sur(v, bb[0], A[q]); ins = t1 - A[q]
                for x_, y_ in zip(bb[:-1], bb[1:]):
                    c = sur(x_, y_, t1); ins += c; t1 += c
                ins += sur(bb[-1], w, t1) - (A[q + 1] - A[q])
                cands.append((ins - gain, p, e, q, rev))
    cands.sort(); print("candidates", len(cands), "best est", cands[:3] if cands else None, flush=True)
    improved = False
    for est, p, e, q, rev in cands[:TOPK]:
        key = (tuple(route[p:e + 1]), route[q], route[q + 1], rev)
        if key in tried: continue
        tried.add(key)
        blk = route[p:e + 1]; bb = blk[::-1] if rev else blk
        rest = route[:p] + route[e + 1:]
        qq = q if q < p else q - len(blk)
        rt = rest[:qq + 1] + bb + rest[qq + 1:]
        if sum(is_exc(rt[k], rt[k + 1]) for k in range(n)) > 5: continue
        s0 = min(p, q + 1) - 1
        ce = max(e, q) + 1
        res = retime_from(rt, s0, A[s0], A[-1], ce, A[ce])
        if time.time() - T0 > BUDGET: break
        if res is None or res[0] >= A[-1] - 1e-6:
            continue
        route = rt; dep[s0:], tof[s0:], dv[s0:] = res[1], res[2], res[3]
        print(f"  block {[round(INC[i]) for i in bb]} pos {p}-{e} -> after pos {q} (inc {INC[route[q] if q < len(route) else 0]:.0f}) est {est:+.2f}: f = {arrv()[-1]:.3f} [{time.time()-T0:.0f}s]", flush=True)
        json.dump(dict(x=to_x(dict(route=route, dep=dep, tof=tof)), f=arrv()[-1]), open(OUT, "w"))
        improved = True; break
    if not improved: break
print(f"done {f0:.3f} -> {arrv()[-1]:.3f} ({time.time()-T0:.0f}s)")
