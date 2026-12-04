"""Generalised route skeletons with a 'jump' (one exceptional manoeuvre used for a 20-30 deg plane change).

In key space (key = -inclination for the L180 -> L0 direction, +inclination for L0 -> L180), with the
high-shell tomatoes H sorted by key:
    Lstart --exc--> H[0..a] (forward) --exc jump--> H[b] .. H[a+1] (backward) --exc--> Lmid --exc--> H[b+1..] (forward) --exc--> Lend
(the backward block between a and b is flown in the opposite direction, which changes all the phasing).
The classic skeleton (no jump) is also included. Inside each run the greedy may reorder within D degrees.
"""
import json, sys, time, itertools
import numpy as np
from astro import Problem
import solver
from solver import Router
from lookahead import make_cands


def greedy_segments(P, segs, K=6, w=3.0, start=None, D_high=5.0, D_low=2.5, state=None, upto=None, alpha=0.0, rng=None):
    """segs: list of (tomato list sorted in visiting direction, key array for window logic, enter_with_exception).
    state: resume from a saved partial solution (after segment state['si']); upto: stop after that many segments."""
    R = Router(P)
    R.max_level = 2          # fail fast on infeasible skeletons
    thr_n, thr_e = P.p["dv_max"], P.p["dv_exc"]
    if state is None:
        route, deps, tofs, dvs = [], [], [], []
        t = P.p["t0"]
        first_seg = segs[0][0]
        cur = first_seg[0] if start is None else start
        route.append(cur); visited = {cur}; s0 = 0
    else:
        route, deps, tofs, dvs = (list(state[k]) for k in ("route", "dep", "tof", "dv"))
        t = state["f"]; cur = route[-1]; visited = set(route); s0 = state["si"]
    for si, (tom, key, enter_exc) in enumerate(segs):
        if si < s0:
            continue
        if upto is not None and si >= upto:
            return dict(route=route, dep=deps, tof=tofs, dv=dvs, f=t, si=si)
        rem = [k for k in tom if k not in visited]
        first = True
        while rem:
            thr = thr_e if (first and enter_exc and si > 0) else thr_n
            lo = key[rem[0]]
            D = D_low if P.elements[rem[0], 0] < 1e7 else D_high
            allowed = np.array([k for k in rem if key[k] <= lo + D])
            if len(allowed) > K:
                r0, _ = P.eph.rv(cur, t)
                rj, _ = P.eph.rv(allowed, np.full(len(allowed), t))
                cosang = (rj @ r0) / np.linalg.norm(rj, axis=1) / np.linalg.norm(r0)
                ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                allowed = allowed[np.argsort(ang + w * np.abs(key[allowed] - key[cur]))[:K]]
            best = None
            if alpha > 0:
                pool = []
                for j in allowed:
                    r = R.earliest(cur, int(j), t, thr)
                    if r is not None:
                        pool.append((r[0] + r[1], int(j), r))
                if pool:
                    amin = min(p[0] for p in pool)
                    rcl = [p for p in pool if p[0] <= amin + alpha]
                    p = rcl[rng.integers(len(rcl))]; best = (p[1], p[2])
            else:
              for j in allowed:
                r = R.earliest(cur, int(j), t, thr, best_known=(best[1][0] + best[1][1]) if best else np.inf)
                if r is not None and (best is None or r[0] + r[1] < best[1][0] + best[1][1]):
                    best = (int(j), r)
            if best is None:
                return None
            j, (td, tf, dv) = best
            deps.append(td); tofs.append(tf); dvs.append(dv); route.append(j)
            visited.add(j); rem.remove(j); t = td + tf; cur = j; first = False
    return dict(route=route, dep=deps, tof=tofs, dv=dvs, f=t)


def skeletons(P, direction, J=32.0, X=20.0):
    """Yield (name, segs) for all jump skeletons in the given direction (+1: L0->L180, -1: L180->L0)."""
    el = P.elements; low = el[:, 0] < 1e7; inc = np.degrees(el[:, 2])
    key = direction * inc
    Lclus = {c: np.where(low & (np.abs(inc - c) < 45))[0] for c in (0.0, 90.0, 180.0)}
    Ls = sorted(Lclus.items(), key=lambda kv: direction * kv[0])
    Lstart, Lmid, Lend = [v for _, v in Ls]
    kmid = direction * 90.0
    H = np.where(~low)[0]; H = H[np.argsort(key[H])]
    m = len(H)
    asc = lambda arr: list(np.asarray(arr)[np.argsort(key[arr])])
    keyrev = -key
    seg_ls = (asc(Lstart), key, False)
    # classic: H[0..s] forward, Lmid, H[s+1..] forward
    for s in range(m - 1):
        if abs(key[H[s]] - kmid) <= 3.0 and abs(key[H[s + 1]] - kmid) <= 3.0:
            yield (f"classic s={s}", [seg_ls, (list(H[:s + 1]), key, True), (asc(Lmid), key, True),
                                       (list(H[s + 1:]), key, True), (asc(Lend), key, True)])
    # jump: H[0..a] fwd, jump to H[b], H[b..a+1] backward, Lmid, H[b+1..] fwd
    for a in range(m - 3):
        for b in range(a + 2, m - 1):
            if key[H[b]] - key[H[a]] > J:
                break
            if abs(key[H[a + 1]] - kmid) > X or abs(key[H[b + 1]] - kmid) > X:
                continue
            back = list(H[a + 1:b + 1][::-1])
            yield (f"jump a={a} b={b} ({key[H[a]]:.0f}->{key[H[b]]:.0f}, back to {key[H[a+1]]:.0f}, resume {key[H[b+1]]:.0f})",
                   [seg_ls, (list(H[:a + 1]), key, True), (back, keyrev, True), (asc(Lmid), key, True),
                    (list(H[b + 1:]), key, True), (asc(Lend), key, True)])


def lane_skeletons(P, direction, split_s, Lb_range=range(4, 11), J=31.0):
    """Classic skeleton (L90 after H[split_s]) + one 'two-lane block': ... H[a] --exc jump--> H[a+Lb],
    then every other tomato going back down, then the rest going up, then continue with H[a+Lb+1]."""
    el = P.elements; low = el[:, 0] < 1e7; inc = np.degrees(el[:, 2])
    key = direction * inc
    Lclus = {c: np.where(low & (np.abs(inc - c) < 45))[0] for c in (0.0, 90.0, 180.0)}
    Ls = sorted(Lclus.items(), key=lambda kv: direction * kv[0])
    Lstart, Lmid, Lend = [v for _, v in Ls]
    H = np.where(~low)[0]; H = H[np.argsort(key[H])]; m = len(H)
    asc = lambda arr: list(np.asarray(arr)[np.argsort(key[arr])])
    for a in range(0, m - 3):
        for Lb in Lb_range:
            top = a + Lb
            if top >= m - 1 or key[H[top]] - key[H[a]] > J or key[H[top]] - key[H[a]] < 10.0:
                continue
            if a < split_s < top or a == split_s:      # block must not contain the L90 attachment point
                continue
            blk = list(H[a + 1:top + 1])               # ascending
            down = blk[::-1][0::2]                     # top, top-2, ...
            up = [x for x in blk if x not in set(down)]
            lane = down + up
            kb = key.copy().astype(float)
            for r, x in enumerate(lane):
                kb[x] = 1e4 + r                         # follow lane order (window may swap neighbours)
            def runs(lo, hi):                           # H[lo..hi] inclusive, ascending
                return list(H[lo:hi + 1]) if hi >= lo else []
            if top <= split_s:
                segs = [(asc(Lstart), key, False), (runs(0, a), key, True), (lane, kb, True),
                        (runs(top + 1, split_s), key, False), (asc(Lmid), key, True),
                        (runs(split_s + 1, m - 1), key, True), (asc(Lend), key, True)]
            else:
                segs = [(asc(Lstart), key, False), (runs(0, split_s), key, True), (asc(Lmid), key, True),
                        (runs(split_s + 1, a), key, True), (lane, kb, True),
                        (runs(top + 1, m - 1), key, False), (asc(Lend), key, True)]
            segs = [sg for sg in segs if len(sg[0])]
            yield (f"lane a={a} Lb={Lb} ({key[H[a]]:.0f}->{key[H[top]]:.0f})", segs)


if __name__ == "__main__":
    P = Problem(sys.argv[1]); out = sys.argv[2]
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 3600
    dirs = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [-1, 1]
    sample = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    rng = np.random.default_rng(seed)
    t0 = time.time(); best = None; res = []
    try:
        best = json.load(open(out)); best = dict(f=best["f"])
    except Exception:
        best = None
    for direction in dirs:
        mode = sys.argv[7] if len(sys.argv) > 7 else "jump"
        if mode.startswith("lane:"):
            allsk = list(lane_skeletons(P, direction, int(mode.split(":")[1])))
        else:
            allsk = list(skeletons(P, direction))
        if sample and len(allsk) > sample:
            idx = rng.choice(len(allsk), sample, replace=False); allsk = [allsk[i] for i in sorted(idx)]
        cache = {}
        for name, segs in allsk:
            if time.time() - t0 > budget:
                break
            # cache the greedy state just before the first exception-entered segment that is not shared
            cut = 2
            for i in range(1, len(segs)):
                if segs[i][1] is not segs[0][1]:      # first segment with a custom key (the lane block)
                    cut = i; break
            pre_key = tuple(tuple(sg[0]) for sg in segs[:cut])
            if pre_key not in cache:
                cache.clear()
                cache[pre_key] = greedy_segments(P, segs, upto=cut)
            st = cache[pre_key]
            if st is None:
                continue
            try:
                sol = greedy_segments(P, segs, state=st)
            except Exception:
                sol = None
            if sol is None:
                continue
            exc = sum(d > P.p["dv_max"] for d in sol["dv"])
            if exc > P.p["n_exc"] or len(sol["route"]) != P.N:
                continue
            res.append((sol["f"], direction, name))
            print(f"  {sol['f']:.3f} dir={direction} {name} ({time.time()-t0:.0f}s)", flush=True)
            if best is None or sol["f"] < best["f"]:
                best = sol
                json.dump(dict(x=solver.to_x(sol), f=sol["f"], skeleton=name, direction=direction), open(out, "w"))
                print(f"NEW BEST f={sol['f']:.3f} dir={direction} {name}", flush=True)
    res.sort()
    print("top 10:")
    for r in res[:10]:
        print(f"  {r[0]:.3f} dir={r[1]} {r[2]}")
