#include <keplerian_toolbox/lambert_problem.hpp>
#include <limits>
using namespace kep_toolbox;
extern "C" void min_dv(int n, const double* r1, const double* r2, const double* tof, const double* vd, const double* va,
                       double mu, int max_revs, double* out) {
  for (int k = 0; k < n; ++k) {
    array3D a{r1[3*k], r1[3*k+1], r1[3*k+2]}, b{r2[3*k], r2[3*k+1], r2[3*k+2]};
    double best = std::numeric_limits<double>::infinity();
    for (int cw = 0; cw < 2; ++cw) {
      try {
        lambert_problem lp(a, b, tof[k], mu, cw, max_revs);
        auto& V1 = lp.get_v1(); auto& V2 = lp.get_v2();
        for (size_t i = 0; i < V1.size(); ++i) {
          double d1 = 0, d2 = 0;
          for (int j = 0; j < 3; ++j) { d1 += (V1[i][j]-vd[3*k+j])*(V1[i][j]-vd[3*k+j]); d2 += (V2[i][j]-va[3*k+j])*(V2[i][j]-va[3*k+j]); }
          double t = std::sqrt(d1) + std::sqrt(d2);
          if (t < best) best = t;
        }
      } catch (...) {}
    }
    out[k] = best;
  }
}
