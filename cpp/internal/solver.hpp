// Simplex projections and the FISTA driver behind both optimisers.

#ifndef QC_INTERNAL_SOLVER_HPP
#define QC_INTERNAL_SOLVER_HPP

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "../quantcore.h"
#include "linalg.hpp"

namespace qc {

// Exact Euclidean projection onto {w >= 0, sum w = 1} -- Duchi et al. (2008).
inline void project_simplex(const double* v, int N, double* out) {
    std::vector<double> u(v, v + N);
    std::sort(u.begin(), u.end(), std::greater<double>());

    double css = 0.0, theta = 0.0;
    for (int j = 0; j < N; ++j) {
        css += u[j];
        const double t = (css - 1.0) / static_cast<double>(j + 1);
        if (u[j] - t > 0.0) theta = t;   // keep the largest qualifying j
    }
    for (int i = 0; i < N; ++i) out[i] = std::max(v[i] - theta, 0.0);
}

// Exact projection onto {y >= 0, c'y = 1}, in closed form.
//
// KKT gives y_i(lam) = max(0, v_i - lam*c_i), so the problem is rooting
// g(lam) = c'y(lam) - 1. g is piecewise linear with breakpoints at v_i/c_i;
// sort those and the root on each interval is available directly. O(N log N),
// no iteration -- this runs inside every FISTA step, and the bisection it
// replaced dominated the whole frontier solve.
//
// Returns false when c has no positive entry: the set is then empty.
inline bool project_scaled_simplex(const double* v, const double* c, int N,
                                   double* out) {
    bool any_pos = false;
    for (int i = 0; i < N; ++i)
        if (c[i] > 0.0) { any_pos = true; break; }
    if (!any_pos) return false;

    struct Break { double lam, cv, c2; bool positive; };

    std::vector<Break> bp;
    bp.reserve(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        if (c[i] == 0.0) continue;   // contributes nothing to the constraint
        bp.push_back({v[i] / c[i], c[i] * v[i], c[i] * c[i], c[i] > 0.0});
    }
    if (bp.empty()) return false;

    std::sort(bp.begin(), bp.end(),
              [](const Break& a, const Break& b) { return a.lam < b.lam; });

    const int m = static_cast<int>(bp.size());

    // On interval (bp[k-1], bp[k]) a c>0 coordinate is active at sorted
    // position >= k, a c<0 one at position < k: suffix and prefix sums.
    std::vector<double> suf_a(m + 1, 0.0), suf_b(m + 1, 0.0);
    for (int k = m - 1; k >= 0; --k) {
        suf_a[k] = suf_a[k + 1] + (bp[k].positive ? bp[k].cv : 0.0);
        suf_b[k] = suf_b[k + 1] + (bp[k].positive ? bp[k].c2 : 0.0);
    }
    std::vector<double> pre_a(m + 1, 0.0), pre_b(m + 1, 0.0);
    for (int k = 0; k < m; ++k) {
        pre_a[k + 1] = pre_a[k] + (bp[k].positive ? 0.0 : bp[k].cv);
        pre_b[k + 1] = pre_b[k] + (bp[k].positive ? 0.0 : bp[k].c2);
    }

    const double inf = std::numeric_limits<double>::infinity();
    for (int k = 0; k <= m; ++k) {
        const double B = suf_b[k] + pre_b[k];
        if (!(B > 0.0)) continue;
        const double lam = (suf_a[k] + pre_a[k] - 1.0) / B;

        const double lo = (k == 0) ? -inf : bp[k - 1].lam;
        const double hi = (k == m) ? inf : bp[k].lam;
        // The root can land a rounding error outside its own bracket.
        const double span = std::max(std::fabs(lam), 1.0) * 1e-12;
        if (lam >= lo - span && lam <= hi + span) {
            for (int i = 0; i < N; ++i) out[i] = std::max(0.0, v[i] - lam * c[i]);
            return true;
        }
    }
    return false;
}

constexpr int kCheckEvery = 10;
constexpr double kFtol = 1e-14;   // a couple of ulps above double epsilon

// Minimise y'Sy over the set defined by `project`, FISTA with adaptive restart.
//
// Convergence is declared on the objective, not the iterate. The step norm
// plateaus at a nonzero floor because a restart leaves w unchanged, and the
// fixed-point residual plateaus at ~step times the gradient's rounding error --
// both ran every solve to max_iter having converged in ~200 iterations.
//
// `lip` (2 * spectral norm) may be supplied to skip the power iteration.
template <typename ProjFn>
int fista_quadratic(const double* S, int N, int max_iter, double tol,
                    ProjFn&& project, double* w, double lip = -1.0) {
    std::vector<double> z(w, w + N), w_new(N), grad(N), scratch(N), cand(N),
        probe(N);

    if (!(lip > 0.0)) lip = 2.0 * spectral_norm(S, N);
    // A hair of slack on 1/L absorbs the power-iteration error.
    const double stepsz = (lip > 0.0) ? (0.98 / lip) : 1.0;

    double t = 1.0;
    double f_prev = quad_form(S, w, N, scratch.data());
    double f_ref = f_prev;
    int status = QC_ERR_NOCONVERGE;

    for (int it = 0; it < max_iter; ++it) {
        symv(S, z.data(), N, grad.data());
        for (int i = 0; i < N; ++i) cand[i] = z[i] - stepsz * 2.0 * grad[i];
        project(cand.data(), w_new.data());

        const double f_new = quad_form(S, w_new.data(), N, scratch.data());
        const double t_new = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));

        if (f_new > f_prev) {
            std::copy(w, w + N, z.begin());   // restart: momentum overshot
            t = 1.0;
        } else {
            const double beta = (t - 1.0) / t_new;
            for (int i = 0; i < N; ++i) z[i] = w_new[i] + beta * (w_new[i] - w[i]);
            t = t_new;
            std::copy(w_new.begin(), w_new.end(), w);
            f_prev = f_new;
        }

        if (it % kCheckEvery == kCheckEvery - 1) {
            const double scale = std::max(std::fabs(f_prev), 1e-300);
            if ((f_ref - f_prev) <= kFtol * scale) { status = QC_OK; break; }
            f_ref = f_prev;

            if (tol > 0.0) {
                // A clean solve can still satisfy the strict residual test.
                symv(S, w, N, grad.data());
                for (int i = 0; i < N; ++i) cand[i] = w[i] - stepsz * 2.0 * grad[i];
                project(cand.data(), probe.data());
                double resid = 0.0;
                for (int i = 0; i < N; ++i) {
                    const double d = probe[i] - w[i];
                    resid += d * d;
                }
                if (std::sqrt(resid) < tol) { status = QC_OK; break; }
            }
        }
    }
    return status;
}

}  // namespace qc

#endif  // QC_INTERNAL_SOLVER_HPP
