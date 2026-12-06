"""
Ekzekutim i gjatë (p.sh. në Kaggle, deri në 12 orë, 4 CPU).

Çdo "worker" punon në një proces më vete dhe ruan zgjidhjen VETËM nëse është më e mirë dhe VALID
(kontrollohet me Lambert-in e pykep). Rezultatet: out/<instanca>_best.json + out/submission_<problem>.json

    python run_kaggle.py --hours 11.5
"""
import argparse, json, os, sys, time, traceback
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(os.getcwd(), "out")
FILES = {"easy": "problems/easy.kttsp", "medium": "problems/medium.kttsp", "hard": "problems/hard.kttsp"}
PROBLEM_ID = {"easy": "small", "medium": "medium", "hard": "large"}
# rough duration of one DP pass (hours, measured here; Kaggle CPUs may be ~1.5x slower) -> never start a pass
# that cannot finish before the deadline (Kaggle discards the output if the 12 h limit is hit)
EST_H = {"easy": {("spare", 5): .1, ("plain", 5): .05, ("spare", 4): .05, ("plain", 6): .1},
         "medium": {("spare", 5): 1.2, ("plain", 5): .5, ("spare", 4): .5, ("plain", 6): 1.8},
         "hard": {("spare", 5): 4.5, ("plain", 5): 1.8, ("spare", 4): 1.8, ("plain", 6): 4.5}}


def log(tag, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {tag}: {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a") as f:
        f.write(line + "\n")


def load_sol(P, path):
    x = json.load(open(path))["x"]; n = P.N - 1
    return dict(route=[int(v) for v in x[2 * n:]], dep=list(x[:n]), tof=list(x[n:2 * n]), f=x[n - 1] + x[2 * n - 1])


def valid(P, x):
    import astro
    n = P.N - 1
    t, tof, pi = np.array(x[:n]), np.array(x[n:2 * n]), np.array(x[2 * n:]).astype(int)
    if sorted(pi.tolist()) != list(range(P.N)) or np.any(t[1:] < t[:-1] + tof[:-1] - 1e-9) or t[0] < 0:
        return False
    r1, vd = P.eph.rv(pi[:-1], t); r2, va = P.eph.rv(pi[1:], t + tof)
    dv = (astro.pykep_min_dv if astro.USE_PYKEP_LAMBERT else astro.lambert_min_dv)(r1, r2, tof * 86400.0, vd, va)
    return (dv <= P.p["dv_exc"]).all() and (dv > P.p["dv_max"]).sum() <= P.p["n_exc"]


def save_if_better(inst, P, sol, tag):
    """Atomic-ish: re-read the current best, write only if strictly better and valid."""
    import solver
    lock = os.path.join(OUT, inst + ".lock")
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL); os.close(fd); break
        except FileExistsError:
            time.sleep(0.2)
    try:
        path = os.path.join(OUT, f"{inst}_best.json")
        cur = json.load(open(path))["f"] if os.path.exists(path) else np.inf
        x = solver.to_x(sol)
        if sol["f"] < cur - 1e-6 and valid(P, x):
            json.dump(dict(x=x, f=sol["f"], by=tag), open(path, "w"))
            d = {"decisionVector": [float(v) for v in x], "problem": PROBLEM_ID[inst],
                 "challenge": "spoc-4-keplerian-tomato-traveling-salesperson",
                 "name": "Lulaj KTTSP", "description": "greedy + Balas-Simonetti DP"}
            json.dump([d], open(os.path.join(OUT, f"submission_{PROBLEM_ID[inst]}.json"), "w"), indent=2)
            log(tag, f"NEW BEST {inst}: {cur:.3f} -> {sol['f']:.3f}")
            return True
        return False
    finally:
        os.remove(lock)


def dp_chain(inst, deadline, tag, start_path=None):
    """Iterate DP passes (spare-DP k=5, DP k=5, spare-DP k=4) from the current best until no gain / time out."""
    from astro import Problem
    import bsdp, bsdp_spare
    P = Problem(os.path.join(HERE, FILES[inst]))
    passes = [("spare", 5), ("plain", 5), ("spare", 4), ("plain", 6)]
    stall = 0; i = 0
    while time.time() < deadline and stall < len(passes):
        src = start_path or os.path.join(OUT, f"{inst}_best.json")
        start_path = None
        s = load_sol(P, src)
        kind, k = passes[i % len(passes)]; i += 1
        need = EST_H[inst][(kind, k)] * 3600
        if time.time() + need > deadline:
            log(tag, f"{inst} DP {kind} k={k}: not enough time left, skipped"); stall += 1; continue
        log(tag, f"{inst} DP {kind} k={k} from f={s['f']:.3f}")
        mod = bsdp_spare if kind == "spare" else bsdp
        try:
            r = mod.bsdp(P, s["route"], s["dep"], s["tof"], k=k, log=False)
        except Exception:
            log(tag, traceback.format_exc()); stall += 1; continue
        if save_if_better(inst, P, r, tag):
            stall = 0
        else:
            stall += 1
            log(tag, f"{inst} DP {kind} k={k}: no gain ({r['f']:.3f})")


def multistart_then_dp(inst, deadline, tag, seed, ms_hours, force_dir=None):
    """Randomised multi-start greedy; the best route found then goes through the DP chain."""
    from astro import Problem
    import solver
    P = Problem(os.path.join(HERE, FILES[inst]))
    rng = np.random.default_rng(seed)
    inc = np.degrees(P.elements[:, 2]); low = P.elements[:, 0] < 1e7
    h90 = np.sort(inc[~low & (np.abs(inc - 90) < 2.5)])
    best = None; t_end = min(deadline, time.time() + ms_hours * 3600)
    while time.time() < t_end:
        rev = bool(rng.integers(2)) if force_dir is None else force_dir == "rev"
        sweeps, _ = solver.clusters(P)
        start = int(rng.choice(sweeps[4] if rev else sweeps[0]))
        p = dict(K=int(rng.integers(4, 9)), start=start, reverse=rev,
                 split=float(rng.choice(h90[:-1]) + 1e-9), w=float(rng.choice([3.0, 10.0, 30.0])))
        try:
            sol = solver.greedy(P, log=False, **p)
        except Exception:
            continue
        if best is None or sol["f"] < best["f"]:
            best = sol
            log(tag, f"{inst} multistart best {sol['f']:.3f} {p}")
    if best is None:
        return
    path = os.path.join(OUT, f"{inst}_ms_{tag}.json")
    json.dump(dict(x=solver.to_x(best), f=best["f"]), open(path, "w"))
    save_if_better(inst, P, best, tag)
    dp_chain(inst, deadline, tag, start_path=path)


def ils_worker(inst, deadline, tag, seed):
    """Iterated Local Search (perturb a window + exact DP repair) from the current best, until the deadline."""
    from astro import Problem
    import ils
    P = Problem(os.path.join(HERE, FILES[inst]))
    path = os.path.join(OUT, f"{inst}_best.json")
    I = ils.ILS(P, load_sol(P, path), seed=seed)
    it = 0
    while time.time() < deadline - 600:
        it += 1
        if it % 50 == 0:                      # pick up improvements found by the other workers
            cur = load_sol(P, path)
            if cur["f"] < I.f - 1e-6:
                I.set(cur)
        try:
            g = I.step(int(I.rng.integers(6, 15)))
        except Exception:
            continue
        if g:
            save_if_better(inst, P, dict(route=I.route, dep=I.dep, tof=I.tof, f=I.f), tag)


def skel_grasp_then_dp(inst, deadline, tag, seed, grasp_hours, mode, direction, split_s, a, b):
    """GRASP over a fixed improved skeleton (jump / two-lane block), then the DP chain on the best routes."""
    from astro import Problem
    import solver, skel
    P = Problem(os.path.join(HERE, FILES[inst]))
    gen = skel.lane_skeletons(P, direction, split_s) if mode == "lane" else skel.skeletons(P, direction)
    pat = f"a={a} Lb={b} " if mode == "lane" else f"jump a={a} b={b} "
    segs = next(sg for name, sg in gen if pat in name + " ")
    rng = np.random.default_rng(seed); starts = list(segs[0][0]); top = []
    t_end = min(deadline - 3 * 3600 * (1 if inst == "hard" else 0.3), time.time() + grasp_hours * 3600)
    while time.time() < t_end:
        p = dict(K=int(rng.integers(5, 10)), w=float(rng.choice([1.0, 3.0, 10.0])),
                 D_high=float(rng.choice([4.0, 5.0, 6.5])), D_low=float(rng.choice([2.0, 2.5, 3.5])),
                 alpha=float(rng.choice([0.0, 0.01, 0.02, 0.05])), start=int(rng.choice(starts)))
        try:
            sol = skel.greedy_segments(P, segs, rng=rng, **p)
        except Exception:
            continue
        if sol is None or len(sol["route"]) != P.N or sum(d > P.p["dv_max"] for d in sol["dv"]) > P.p["n_exc"]:
            continue
        top.append(sol); top.sort(key=lambda s: s["f"]); top = top[:3]
        log(tag, f"{inst} grasp {sol['f']:.3f} (best {top[0]['f']:.3f})")
    for i, sol in enumerate(top):
        path = os.path.join(OUT, f"{inst}_grasp_{tag}_{i}.json")
        json.dump(dict(x=solver.to_x(sol), f=sol["f"]), open(path, "w"))
        dp_chain(inst, deadline, f"{tag}.{i}", start_path=path)


def worker(job):
    name, fn, args = job
    try:
        fn(*args)
    except Exception:
        log(name, traceback.format_exc())
    log(name, "done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=11.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    # start from the solutions we already have
    for inst in FILES:
        dst = os.path.join(OUT, f"{inst}_best.json")
        if not os.path.exists(dst):
            src = os.path.join(HERE, "solutions", f"{inst}_best.json")
            d = json.load(open(src)); json.dump(dict(x=d["x"], f=d["f"], by="start"), open(dst, "w"))
    deadline = time.time() + a.hours * 3600
    jobs = [
        ("W1-hard-dp", dp_then_ils, ("hard", deadline, "W1", 5)),                                          # improve current Large
        ("W2-hard-grasp", skel_grasp_then_dp, ("hard", deadline, "W2", 11, 5.0, "jump", -1, 0, 221, 230)),  # new Large routes
        ("W3-med-grasp", skel_grasp_then_dp, ("medium", deadline, "W3", 7, 6.0, "lane", 1, 49, 33, 6)),     # new Medium routes
        ("W4-med-grasp", skel_grasp_then_dp, ("medium", deadline, "W4", 22, 6.0, "lane", 1, 49, 33, 6)),
    ]
    log("main", f"{len(jobs)} workers, {a.hours} h, cpu={os.cpu_count()}")
    with mp.Pool(len(jobs)) as pool:
        pool.map(worker, jobs)
    for inst in FILES:
        log("main", f"{inst}: f = {json.load(open(os.path.join(OUT, f'{inst}_best.json')))['f']:.3f}")
