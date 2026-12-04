"""
Numpy re-implementation of what utils_users.py (ESA SpOC4, KTTSP) does with pykep 2.x:
  - Keplerian ephemerides of the tomatoes (pykep.planet.keplerian, elements [a,e,i,W,w,M])
  - Izzo's Lambert solver (pykep.lambert_problem), both directions, up to max_revs revolutions
  - compute_transfer  = min over all Lambert solutions of |v1 - v_dep| + |v2 - v_arr|

Everything is vectorised: pass arrays of (i_from, i_to, t_start, tof) and get an array of dV.
"""
import numpy as np

MU = 4.904869500000000e12
DAY2SEC = 86400.0


# --------------------------------------------------------------------------- problem file
def load_problem(path):
    header, rows = None, []
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("p "):
            header = line.split()
            continue
        rows.append([float(v) for v in line.split()])
    params = dict(t0=float(header[2]), min_tof=float(header[3]), t_max=float(header[4]),
                  dv_max=float(header[5]), dv_exc=float(header[6]), n_exc=int(float(header[7])))
    return np.asarray(rows), params


# --------------------------------------------------------------------------- ephemerides
class Ephem:
    """Kepler propagation of all tomatoes. Elements: a, e, i, RAAN, argp, M at epoch t0 (days)."""

    def __init__(self, elements, t0=0.0):
        el = np.asarray(elements, float)
        self.a, self.e, inc, W, w, self.M0 = el.T
        self.t0 = t0
        self.n = np.sqrt(MU / self.a ** 3)                       # rad/s
        cW, sW, cw, sw, ci, si = np.cos(W), np.sin(W), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
        # perifocal -> inertial (P, Q unit vectors)
        self.P = np.stack([cW * cw - sW * sw * ci, sW * cw + cW * sw * ci, sw * si], -1)
        self.Q = np.stack([-cW * sw - sW * cw * ci, -sW * sw + cW * cw * ci, cw * si], -1)
        self.h = np.cross(self.P, self.Q)                        # orbit normal
        self.period_days = 2 * np.pi / self.n / DAY2SEC

    def rv(self, idx, t_days):
        idx = np.asarray(idx)
        t = np.asarray(t_days, float)
        a, e, n = self.a[idx], self.e[idx], self.n[idx]
        M = self.M0[idx] + n * (t - self.t0) * DAY2SEC
        M = np.mod(M, 2 * np.pi)
        E = M + e * np.sin(M)
        for _ in range(6):                                       # e < 0.01 -> converges fast
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        cE, sE = np.cos(E), np.sin(E)
        b = a * np.sqrt(1 - e * e)
        xp, yp = a * (cE - e), b * sE
        Edot = n / (1 - e * cE)
        vxp, vyp = -a * sE * Edot, b * cE * Edot
        P, Q = self.P[idx], self.Q[idx]
        r = xp[..., None] * P + yp[..., None] * Q
        v = vxp[..., None] * P + vyp[..., None] * Q
        return r, v


# --------------------------------------------------------------------------- Izzo Lambert
def _hyperF(z):
    Sj = np.ones_like(z); Cj = np.ones_like(z)
    for j in range(40):
        Cj = Cj * (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1)
        Sj = Sj + Cj
    return Sj


def _x2tof(x, N, lam):
    battin, lagrange = 0.01, 0.2
    dist = np.abs(x - 1.0)
    K = lam * lam
    E = x * x - 1.0
    rho = np.abs(E)
    z = np.sqrt(1 + K * E)
    with np.errstate(all="ignore"):
        # Battin series
        eta = z - lam * x
        S1 = 0.5 * (1.0 - lam - x * eta)
        Q = 4.0 / 3.0 * _hyperF(np.where(dist < battin, S1, 0.0))
        tof_b = (eta ** 3 * Q + 4.0 * lam * eta) / 2.0 + N * np.pi / rho ** 1.5
        # Lancaster
        y = np.sqrt(rho)
        g = x * z - lam * E
        d_ell = N * np.pi + np.arccos(np.clip(g, -1, 1))
        f = y * (z - lam * x)
        d_hyp = np.log(np.abs(f + g))
        d = np.where(E < 0, d_ell, d_hyp)
        tof_l = (x - lam * z - d / y) / E
        # Lagrange
        a = 1.0 / (1.0 - x * x)
        alfa_e = 2.0 * np.arccos(np.clip(x, -1, 1))
        beta_e = 2.0 * np.arcsin(np.sqrt(np.clip(lam * lam / a, 0, 1)))
        beta_e = np.where(lam < 0, -beta_e, beta_e)
        tof_ge = a * np.sqrt(np.abs(a)) * ((alfa_e - np.sin(alfa_e)) - (beta_e - np.sin(beta_e)) + 2 * np.pi * N) / 2.0
        alfa_h = 2.0 * np.arccosh(np.maximum(x, 1))
        beta_h = 2.0 * np.arcsinh(np.sqrt(np.abs(-lam * lam / a)))
        beta_h = np.where(lam < 0, -beta_h, beta_h)
        tof_gh = -a * np.sqrt(np.abs(-a)) * ((beta_h - np.sinh(beta_h)) - (alfa_h - np.sinh(alfa_h))) / 2.0
        tof_g = np.where(a > 0, tof_ge, tof_gh)
    return np.where(dist < battin, tof_b, np.where(dist < lagrange, tof_g, tof_l))


def _dTdx(x, T, lam):
    l2 = lam * lam; l3 = l2 * lam
    umx2 = 1.0 - x * x
    y = np.sqrt(1.0 - l2 * umx2)
    y2 = y * y; y3 = y2 * y
    DT = 1.0 / umx2 * (3.0 * T * x - 2.0 + 2.0 * l3 * x / y)
    DDT = 1.0 / umx2 * (3.0 * T + 5.0 * x * DT + 2.0 * (1.0 - l2) * l3 / y3)
    DDDT = 1.0 / umx2 * (7.0 * x * DDT + 8.0 * DT - 6.0 * (1.0 - l2) * l2 * l3 * x / y3 / y2)
    return DT, DDT, DDDT


def _householder(T, x0, N, lam, iters=15):
    x = x0.copy()
    with np.errstate(all="ignore"):
        for _ in range(iters):
            tof = _x2tof(x, N, lam)
            DT, DDT, DDDT = _dTdx(x, tof, lam)
            delta = tof - T
            DT2 = DT * DT
            xn = x - delta * (DT2 - delta * DDT / 2.0) / (DT * (DT2 - delta * DDT) + DDDT * delta * delta / 6.0)
            xn = np.where(np.isfinite(xn), xn, x)
            x = np.clip(xn, -0.999999999, 1e6)
    return x


def lambert_min_dv(r1, r2, tof_s, v_dep, v_arr, max_revs=20, return_v1=False):
    """Vectorised over leading dim. Returns min dV over cw in {False, True} and all multi-rev branches."""
    best = np.full(r1.shape[0], np.inf)
    bestv1 = np.zeros_like(r1)
    R1 = np.linalg.norm(r1, axis=-1); R2 = np.linalg.norm(r2, axis=-1)
    c = np.linalg.norm(r2 - r1, axis=-1)
    s = (c + R1 + R2) / 2.0
    ir1 = r1 / R1[:, None]; ir2 = r2 / R2[:, None]
    ih = np.cross(ir1, ir2)
    ih = ih / np.linalg.norm(ih, axis=-1)[:, None]
    lam2 = 1.0 - c / s
    lam0 = np.sqrt(np.maximum(lam2, 0))
    retro = ih[:, 2] < 0
    it1_p = np.cross(ih, ir1); it2_p = np.cross(ih, ir2)
    it1_r = np.cross(ir1, ih); it2_r = np.cross(ir2, ih)
    gamma = np.sqrt(MU * s / 2.0)
    rho = (R1 - R2) / c
    sigma = np.sqrt(np.maximum(1 - rho * rho, 0))
    T = np.sqrt(2.0 * MU / s ** 3) * tof_s

    for cw in (False, True):
        lam = np.where(retro, -lam0, lam0)
        it1 = np.where(retro[:, None], it1_r, it1_p)
        it2 = np.where(retro[:, None], it2_r, it2_p)
        if cw:
            lam = -lam; it1 = -it1; it2 = -it2
        it1 = it1 / np.linalg.norm(it1, axis=-1)[:, None]
        it2 = it2 / np.linalg.norm(it2, axis=-1)[:, None]
        l3 = lam ** 3
        T00 = np.arccos(lam) + lam * np.sqrt(1 - lam * lam)
        T1 = 2.0 / 3.0 * (1.0 - l3)
        Nmax = np.floor(T / np.pi).astype(int)
        # check whether Nmax revs really possible (Halley for T_min)
        T0 = T00 + Nmax * np.pi
        chk = (Nmax > 0) & (T < T0)
        if chk.any():
            xo = np.zeros(chk.sum()); Ni = Nmax[chk]; li = lam[chk]
            Tm = T0[chk].copy()
            with np.errstate(all="ignore"):
                for _ in range(13):
                    DT, DDT, DDDT = _dTdx(xo, Tm, li)
                    xn = np.where(DT != 0, xo - DT * DDT / (DDT * DDT - DT * DDDT / 2.0), xo)
                    Tm = _x2tof(xn, Ni, li)
                    xo = xn
            Nm = Nmax[chk]
            Nm = np.where(Tm > T[chk], Nm - 1, Nm)
            Nmax[chk] = Nm
        Nmax = np.minimum(Nmax, max_revs)

        def vel_dv(x, mask):
            y = np.sqrt(1.0 - lam * lam + lam * lam * x * x)
            vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / R1
            vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / R2
            vt = gamma * sigma * (y + lam * x)
            v1 = vr1[:, None] * ir1 + (vt / R1)[:, None] * it1
            v2 = vr2[:, None] * ir2 + (vt / R2)[:, None] * it2
            dv = np.linalg.norm(v1 - v_dep, axis=-1) + np.linalg.norm(v2 - v_arr, axis=-1)
            dv = np.where(mask & np.isfinite(dv), dv, np.inf)
            return dv, v1

        # single revolution
        with np.errstate(all="ignore"):
            x0 = np.where(T >= T00, -(T - T00) / (T - T00 + 4.0),
                          np.where(T <= T1, T1 * (T1 - T) / (2.0 / 5.0 * (1 - l3 * lam * lam)) + 1.0,
                                   (T / T00) ** (0.69314718055994529 / np.log(T1 / T00)) - 1.0))
        x = _householder(T, x0, 0, lam)
        dv, v1 = vel_dv(x, np.ones_like(best, bool))
        b = dv < best; bestv1[b] = v1[b]; best = np.where(b, dv, best)
        # multi revolution
        for N in range(1, int(Nmax.max(initial=0)) + 1):
            m = Nmax >= N
            if not m.any():
                break
            sel = np.nonzero(m)[0]
            Ts, ls = T[sel], lam[sel]
            tmp = ((N * np.pi + np.pi) / (8.0 * Ts)) ** (2.0 / 3.0)
            xl = _householder(Ts, (tmp - 1) / (tmp + 1), N, ls)
            tmp = ((8.0 * Ts) / (N * np.pi)) ** (2.0 / 3.0)
            xr = _householder(Ts, (tmp - 1) / (tmp + 1), N, ls)
            for xx in (xl, xr):
                full = np.zeros_like(best); full[sel] = xx
                dv, v1 = vel_dv(full, m)
                b = dv < best; bestv1[b] = v1[b]; best = np.where(b, dv, best)
    return (best, bestv1) if return_v1 else best


# Optional: pykep's ORIGINAL C++ Lambert solver (esa/pykep v2.6.4, compiled into libpklam.so).
# ~14x faster than the numpy version and bit-for-bit the code used by the official evaluator.
import ctypes, os
_LIB = None
try:
    _LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libpklam.so"))
    _P = ctypes.POINTER(ctypes.c_double)
    _LIB.min_dv.argtypes = [ctypes.c_int, _P, _P, _P, _P, _P, ctypes.c_double, ctypes.c_int, _P]
except OSError:
    _LIB = None
USE_PYKEP_LAMBERT = _LIB is not None


def pykep_min_dv(r1, r2, tof_s, vd, va, max_revs=20):
    arrs = [np.ascontiguousarray(a, dtype=np.float64) for a in (r1, r2, tof_s, vd, va)]
    out = np.zeros(len(arrs[2]))
    _LIB.min_dv(len(out), *[a.ctypes.data_as(_P) for a in arrs], MU, max_revs, out.ctypes.data_as(_P))
    return out


class Problem:
    def __init__(self, path, max_revs=20):
        self.elements, self.p = load_problem(path)
        self.N = len(self.elements)
        self.eph = Ephem(self.elements, self.p["t0"])
        self.max_revs = max_revs

    def dv(self, i_from, i_to, t_start, tof):
        i_from, i_to, t_start, tof = np.broadcast_arrays(np.asarray(i_from), np.asarray(i_to),
                                                         np.asarray(t_start, float), np.asarray(tof, float))
        shape = i_from.shape
        i_from, i_to, t_start, tof = (a.ravel() for a in (i_from, i_to, t_start, tof))
        r1, v1 = self.eph.rv(i_from, t_start)
        r2, v2 = self.eph.rv(i_to, t_start + tof)
        if USE_PYKEP_LAMBERT:
            return pykep_min_dv(r1, r2, tof * DAY2SEC, v1, v2, self.max_revs).reshape(shape)
        return lambert_min_dv(r1, r2, tof * DAY2SEC, v1, v2, self.max_revs).reshape(shape)
