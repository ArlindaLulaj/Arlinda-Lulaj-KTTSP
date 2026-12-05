// Simulated annealing on a path with fixed endpoints, with a time-dependent surrogate leg cost.
// leg duration = G[di_bin][delta_bin] where delta = relative argument of latitude of the two tomatoes
// at departure time (computed exactly from the Kepler phases), di = |inclination difference|.
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

static int m, ND, NI;
static const double *U0, *NN, *INC, *G, *IE;   // phases (rad), mean motion (rad/day), inc (deg), table, di edges
static double DB;                              // delta bin width (deg)
static int NDX, NIX; static const double *GX, *IEX; static double DBX; static int KEXC=0;

static inline double leg(int p, int q, double t) {
    double di = std::fabs(INC[q] - INC[p]);
    int bi = -1;
    for (int k = 0; k < NI; k++) if (di >= IE[k] && di < IE[k + 1]) { bi = k; break; }
    if (bi < 0) return 99.0;
    double d = U0[q] - U0[p] + (NN[q] - NN[p]) * t;
    d = std::remainder(d, 2 * M_PI) * 180.0 / M_PI + 180.0;      // 0..360
    double x = d / DB - 0.5; int b0 = (int)std::floor(x); double w = x - b0;
    int i0 = (b0 % ND + ND) % ND, i1 = (i0 + 1) % ND;
    return (1 - w) * G[bi * ND + i0] + w * G[bi * ND + i1];
}

static inline double legx(int p, int q, double t) {
    double di = std::fabs(INC[q] - INC[p]);
    int bi = -1;
    for (int k = 0; k < NIX; k++) if (di >= IEX[k] && di < IEX[k + 1]) { bi = k; break; }
    if (bi < 0) return 99.0;
    double d = U0[q] - U0[p] + (NN[q] - NN[p]) * t;
    d = std::remainder(d, 2 * M_PI) * 180.0 / M_PI + 180.0;
    double x = d / DBX - 0.5; int b0 = (int)std::floor(x); double w = x - b0;
    int i0 = (b0 % NDX + NDX) % NDX, i1 = (i0 + 1) % NDX;
    return (1 - w) * GX[bi * NDX + i0] + w * GX[bi * NDX + i1];
}
// two-state version: T holds 2 values per position (no exception used / one used)
static double evalFrom2(const int *o, int p, double *T) {
    double a = T[2*p], b = T[2*p+1];
    for (int k = p; k < m - 1; k++) {
        double na = a + leg(o[k], o[k+1], a);
        double nb = std::min(b + leg(o[k], o[k+1], b), a + legx(o[k], o[k+1], a));
        a = na; b = nb; T[2*(k+1)] = a; T[2*(k+1)+1] = b;
    }
    return KEXC ? std::min(a, b) : a;
}
static double evalFrom(const int *o, int p, double *T) {
    double t = T[p];
    for (int k = p; k < m - 1; k++) { t += leg(o[k], o[k + 1], t); T[k + 1] = t; }
    return t;
}

extern "C" double sa(int m_, const double *u0, const double *nn, const double *inc, int nd, int ni,
                     const double *g, const double *ie, double t0, int *order, long iters,
                     double temp0, double temp1, int seed, int maxrev) {
    m = m_; U0 = u0; NN = nn; INC = inc; ND = nd; NI = ni; G = g; IE = ie; DB = 360.0 / nd;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<int> cur(order, order + m), cand(m), best(cur);
    std::vector<double> T(2*m), Tc(2*m);
    T[0] = t0; T[1] = 1e9; double fc = evalFrom2(cur.data(), 0, T.data()), fb = fc;
    for (long it = 0; it < iters; it++) {
        double temp = temp0 * std::pow(temp1 / temp0, (double)it / iters);
        int type = rng() % 3, p;
        cand = cur;
        if (type == 0) {                       // or-opt: move block
            int L = 1 + rng() % 3; int i = 1 + rng() % (m - 1 - L); if (i + L > m - 1) continue;
            int j = 1 + rng() % (m - 1 - L);   // insertion index in the reduced list
            std::vector<int> blk(cur.begin() + i, cur.begin() + i + L), rest;
            rest.reserve(m);
            for (int k = 0; k < m; k++) if (k < i || k >= i + L) rest.push_back(cur[k]);
            if (j == i) continue;
            if (rng() % 4 == 0) std::reverse(blk.begin(), blk.end());
            rest.insert(rest.begin() + j, blk.begin(), blk.end());
            cand = rest; p = std::min(i, j) - 1;
        } else if (type == 1) {                // reversal
            int i = 1 + rng() % (m - 2); int L = 2 + rng() % maxrev; int j = std::min(m - 2, i + L);
            if (j <= i) continue;
            std::reverse(cand.begin() + i, cand.begin() + j + 1); p = i - 1;
        } else {                               // swap
            int i = 1 + rng() % (m - 2); int j = 1 + rng() % (m - 2); if (i == j) continue;
            std::swap(cand[i], cand[j]); p = std::min(i, j) - 1;
        }
        if (p < 0) p = 0;
        std::copy(T.begin(), T.begin() + 2*p + 2, Tc.begin());
        double fn = evalFrom2(cand.data(), p, Tc.data());
        if (fn < fc || U(rng) < std::exp((fc - fn) / temp)) {
            cur.swap(cand); T.swap(Tc); fc = fn;
            if (fc < fb) { fb = fc; best = cur; }
        }
    }
    std::copy(best.begin(), best.end(), order);
    return fb;
}

extern "C" double pathcost(int m_, const double *u0, const double *nn, const double *inc, int nd, int ni,
                           const double *g, const double *ie, double t0, const int *order) {
    m = m_; U0 = u0; NN = nn; INC = inc; ND = nd; NI = ni; G = g; IE = ie; DB = 360.0 / nd;
    std::vector<double> T(m); T[0] = t0;
    return evalFrom(order, 0, T.data());
}

extern "C" void set_exc(int k, int ndx, int nix, const double *gx, const double *iex) {
    KEXC = k; NDX = ndx; NIX = nix; GX = gx; IEX = iex; DBX = 360.0 / ndx;
}
