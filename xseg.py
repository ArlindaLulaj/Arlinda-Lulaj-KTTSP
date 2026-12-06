"""Cross-segment relocation: move one tomato to a position in ANOTHER segment (across exceptional legs).
Candidates are ranked with the phase surrogate, then verified exactly (retime from the first change to the end).
usage: python xseg.py instance in.json out.json minutes topk samples...
"""
import json, sys, time
import numpy as np
from astro import Problem, DAY2SEC
from solver import Router, to_x

P = Problem(sys.argv[1]); d = json.load(open(sys.argv[2])); OUT = sys.argv[3]
BUDGET = float(sys.argv[4]) * 60; TOPK = int(sys.argv[5]); SAMPLES = sys.argv[6:]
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
    if HIGH[p] != HIGH[q]: return 99.0
    if not HIGH[p]:                                  # low shell: crude (same plane only)
        if abs(INC[q] - INC[p]) > 4: return 99.0
    di = abs(INC[q] - INC[p]); bi = np.searchsorted(IE, di, side='right') - 1
    if bi >= len(IE) - 1: return 99.0
    dl = np.degrees(np.angle(np.exp(1j * (U0[q] - U0[p] + (NN[q] - NN[p]) * t))))
    x = (dl + 180) / 2 - 0.5; b0 = int(np.floor(x)); w = x - b0
    return (1 - w) * G[bi, b0 % ND] + w * G[bi, (b0 + 1) % ND]


x = d["x"]; route = [int(v) for v in x[2 * n:]]; dep = list(x[:n]); tof = list(x[n:2 * n])
dv = list(P.dv(route[:-1], route[1:], dep, tof))
EXC = {(route[k], route[k + 1]) for k in range(n) if dv[k] > P.p["dv_max"]}
R = Router(P); R.max_level = 2
arrv = lambda: np.r_[0.0, np.array(dep) + np.array(tof)]


def retime_from(rt, p, t, cap):
    D, F, V = [], [], []
    for k in range(p, n):
        thr = P.p["dv_exc"] if (rt[k], rt[k + 1]) in EXC else P.p["dv_max"]
        r = R.earliest(rt[k], rt[k + 1], t, thr)
        if r is None: return None
        D.append(r[0]); F.append(r[1]); V.append(r[2]); t = r[0] + r[1]
        if t > cap + 40: return None                  # hopeless
    return t, D, F, V


def seg_id():
    exc_pos = [k for k in range(n) if (route[k], route[k + 1]) in EXC]
    s = np.zeros(n + 1, int)
    for k in exc_pos: s[k + 1:] += 1
    return s, set(exc_pos)


T0 = time.time(); f0 = arrv()[-1]; tried = set()
print(f"start f = {f0:.3f}", flush=True)
while time.time() - T0 < BUDGET:
    A = arrv(); sid, excp = seg_id(); cands = []
    for p in range(1, n):                                 # node to move (not first/last, not exc endpoint)
        if (p - 1) in excp or p in excp: continue
        u, a, b = route[p], route[p - 1], route[p + 1]
        gain = (A[p + 1] - A[p - 1]) - sur(a, b, A[p - 1])
        for q in range(0, n):                             # insert between q and q+1
            if sid[q] == sid[p] or q in excp or q == p or q == p - 1: continue
            v, w = route[q], route[q + 1]
            if abs(INC[v] - INC[u]) > 8 or HIGH[v] != HIGH[u]: continue
            c_in = sur(v, u, A[q]) + sur(u, w, A[q] + sur(v, u, A[q])) - (A[q + 1] - A[q])
            cands.append((c_in - gain, p, q))
    cands.sort(); print("candidates", len(cands), "best est", cands[:3] if cands else None, flush=True)
    improved = False
    for est, p, q in cands[:TOPK]:
        key = (route[p], route[q], route[q + 1])
        if key in tried: continue
        tried.add(key)
        u = route[p]; rt = route[:p] + route[p + 1:]
        qq = q if q < p else q - 1
        rt = rt[:qq + 1] + [u] + rt[qq + 1:]
        s = min(p, q + 1) - 1
        res = retime_from(rt, s, A[s], A[-1])
        if time.time() - T0 > BUDGET: break
        if res is None or res[0] >= A[-1] - 1e-6:
            continue
        route = rt; dep[s:], tof[s:], dv[s:] = res[1], res[2], res[3]
        print(f"  move tomato {u} (inc {INC[u]:.1f}) pos {p} -> after pos {q}: est {est:+.2f}, f = {arrv()[-1]:.3f} [{time.time()-T0:.0f}s]", flush=True)
        json.dump(dict(x=to_x(dict(route=route, dep=dep, tof=tof)), f=arrv()[-1]), open(OUT, "w"))
        improved = True; break
    if not improved: break
print(f"done {f0:.3f} -> {arrv()[-1]:.3f} ({time.time()-T0:.0f}s)")
