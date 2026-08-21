// Mean-variance engine: Monte-Carlo sampler, optimisers, efficient frontier.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "internal/linalg.hpp"
#include "internal/rng.hpp"
#include "internal/solver.hpp"
#include "quantcore.h"

// Not every libstdc++ ships a working <thread> -- MinGW.org's win32-threads
// build provides the header but no std::thread. Drop to a serial loop instead
// of failing the build.
#if defined(_MSC_VER) || defined(_LIBCPP_VERSION) || defined(_GLIBCXX_HAS_GTHREADS)
#  define QC_HAS_THREADS 1
#else
#  define QC_HAS_THREADS 0
#endif

using qc::bad_dims;
using qc::dot;
using qc::project_scaled_simplex;
using qc::project_simplex;
using qc::quad_form;
using qc::spectral_norm;
using qc::symv;

namespace {

constexpr int kBlock = 512;

// Portfolios are generated in fixed blocks, each block seeded from
// (seed, block index) rather than a thread id, so the cloud depends on the
// seed alone -- any core count reproduces it byte for byte.
void sample_block(int block_idx, int n_in_block, const double* mu,
                  const double* cov, int N, unsigned long long seed, double rf,
                  double* w_out, double* ret_out, double* vol_out,
                  double* sharpe_out) {
    qc::Xoshiro256pp rng(seed ^ (static_cast<std::uint64_t>(block_idx)
                                     * 0x9E3779B97F4A7C15ULL
                                 + 0x632BE59BD9B4E019ULL));
    std::vector<double> w(N), sw(N);

    const int base = block_idx * kBlock;
    for (int k = 0; k < n_in_block; ++k) {
        // Normalised Exp(1) == Dirichlet(1,...,1) == uniform on the simplex.
        // Normalising uniforms instead would bunch the cloud near equal weights.
        double total = 0.0;
        for (int i = 0; i < N; ++i) {
            const double e = rng.exponential();
            w[i] = e;
            total += e;
        }
        if (!(total > 0.0)) {
            for (int i = 0; i < N; ++i) w[i] = 1.0 / N;
        } else {
            for (int i = 0; i < N; ++i) w[i] /= total;
        }

        symv(cov, w.data(), N, sw.data());
        double var = 0.0, ret = 0.0;
        for (int i = 0; i < N; ++i) {
            var += w[i] * sw[i];
            ret += w[i] * mu[i];
        }
        const double vol = std::sqrt(std::max(var, 0.0));

        const int idx = base + k;
        ret_out[idx] = ret;
        vol_out[idx] = vol;
        if (sharpe_out) sharpe_out[idx] = (vol > 0.0) ? (ret - rf) / vol : 0.0;
        if (w_out)
            std::memcpy(w_out + static_cast<std::size_t>(idx) * N, w.data(),
                        sizeof(double) * static_cast<std::size_t>(N));
    }
}

int min_variance_impl(const double* cov, int N, int max_iter, double tol,
                      const double* w_init, double lip, double* w_out) {
    if (N == 1) { w_out[0] = 1.0; return QC_OK; }

    if (w_init) project_simplex(w_init, N, w_out);
    else for (int i = 0; i < N; ++i) w_out[i] = 1.0 / static_cast<double>(N);

    return qc::fista_quadratic(
        cov, N, max_iter, tol,
        [&](const double* v, double* o) { project_simplex(v, N, o); },
        w_out, lip);
}

// Homogenising substitution: minimise y'Sy over {y >= 0, (mu-rf)'y = 1}, then
// rescale w = y/sum(y). Turns a non-convex ratio into a convex QP whose
// feasible set has a closed-form projection.
//
// `w_init` warm-starts the solve (consecutive frontier points sit close
// together); `lip` skips the power iteration.
int max_sharpe_impl(const double* mu, const double* cov, int N, double rf,
                    int max_iter, double tol, const double* w_init, double lip,
                    double* w_out) {
    std::vector<double> c(N);
    bool feasible = false;
    for (int i = 0; i < N; ++i) {
        c[i] = mu[i] - rf;
        if (c[i] > 0.0) feasible = true;
    }
    // No asset beats rf: the tangency portfolio doesn't exist. Fall back to
    // minimum variance and say so, rather than returning something meaningless.
    if (!feasible) {
        min_variance_impl(cov, N, max_iter, tol, w_init, lip, w_out);
        return QC_ERR_DOMAIN;
    }

    std::vector<double> y(N);
    if (w_init) for (int i = 0; i < N; ++i) y[i] = std::max(w_init[i], 0.0);
    else for (int i = 0; i < N; ++i) y[i] = 1.0 / static_cast<double>(N);

    const double c_dot = dot(c.data(), y.data(), N);
    if (std::fabs(c_dot) > 1e-300)
        for (int i = 0; i < N; ++i) y[i] /= c_dot;

    std::vector<double> tmp(N);
    if (project_scaled_simplex(y.data(), c.data(), N, tmp.data())) y = tmp;

    const int status = qc::fista_quadratic(
        cov, N, max_iter, tol,
        [&](const double* v, double* o) {
            if (!project_scaled_simplex(v, c.data(), N, o))
                project_simplex(v, N, o);
        },
        y.data(), lip);

    double s = 0.0;
    for (int i = 0; i < N; ++i) s += y[i];
    if (!(s > 1e-300) || !std::isfinite(s)) {
        min_variance_impl(cov, N, max_iter, tol, w_init, lip, w_out);
        return QC_ERR_SINGULAR;
    }
    for (int i = 0; i < N; ++i) w_out[i] = y[i] / s;

    project_simplex(w_out, N, w_out);   // the rescale drifts by a rounding error
    return status;
}

}  // namespace

extern "C" {

QC_API int qc_random_portfolios(const double* mu, const double* cov, int N,
                                int n_port, unsigned long long seed, double rf,
                                double* w_out, double* ret_out, double* vol_out,
                                double* sharpe_out) {
    if (!mu || !cov || !ret_out || !vol_out) return QC_ERR_NULL;
    if (bad_dims(N) || bad_dims(n_port)) return QC_ERR_DIM;

    const int n_blocks = (n_port + kBlock - 1) / kBlock;

    std::atomic<int> cursor{0};
    auto worker = [&]() {
        for (;;) {
            const int b = cursor.fetch_add(1, std::memory_order_relaxed);
            if (b >= n_blocks) return;
            const int n_in_block = std::min(kBlock, n_port - b * kBlock);
            sample_block(b, n_in_block, mu, cov, N, seed, rf, w_out, ret_out,
                         vol_out, sharpe_out);
        }
    };

#if QC_HAS_THREADS
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    int n_threads =
        static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(n_blocks)));
    if (n_port < 2048) n_threads = 1;   // spawn cost dominates below this

    if (n_threads > 1) {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        return QC_OK;
    }
#endif
    worker();
    return QC_OK;
}

QC_API int qc_min_variance(const double* cov, int N, int max_iter, double tol,
                           double* w_out) {
    if (!cov || !w_out) return QC_ERR_NULL;
    if (bad_dims(N)) return QC_ERR_DIM;
    if (max_iter <= 0) max_iter = 5000;
    if (!(tol > 0.0)) tol = 1e-12;
    return min_variance_impl(cov, N, max_iter, tol, nullptr, -1.0, w_out);
}

QC_API int qc_max_sharpe(const double* mu, const double* cov, int N, double rf,
                         int max_iter, double tol, double* w_out) {
    if (!mu || !cov || !w_out) return QC_ERR_NULL;
    if (bad_dims(N)) return QC_ERR_DIM;
    if (max_iter <= 0) max_iter = 5000;
    if (!(tol > 0.0)) tol = 1e-12;
    return max_sharpe_impl(mu, cov, N, rf, max_iter, tol, nullptr, -1.0, w_out);
}

QC_API int qc_efficient_frontier(const double* mu, const double* cov, int N,
                                 int n_pts, int max_iter, double tol,
                                 double* ret_out, double* vol_out,
                                 double* w_out, int* n_written) {
    if (!mu || !cov || !ret_out || !vol_out || !n_written) return QC_ERR_NULL;
    if (bad_dims(N) || bad_dims(n_pts)) return QC_ERR_DIM;
    *n_written = 0;
    if (max_iter <= 0) max_iter = 1500;
    if (!(tol > 0.0)) tol = 1e-10;

    double mu_min = mu[0], mu_max = mu[0];
    for (int i = 1; i < N; ++i) {
        mu_min = std::min(mu_min, mu[i]);
        mu_max = std::max(mu_max, mu[i]);
    }
    const double spread = std::max(mu_max - mu_min, 1e-6);

    // Every rf < mu_max has a tangency portfolio, and the locus of them IS the
    // efficient frontier -- one solver draws the whole curve, already ordered.
    // Geometric spacing in (mu_max - rf) puts samples where the curvature is.
    const double d_far = spread * 50.0;
    const double d_near = spread * 5e-4;
    const double ratio = std::pow(d_near / d_far, 1.0 / std::max(n_pts - 1, 1));

    std::vector<double> w(N), scratch(N), warm(N);
    std::vector<double> rets, vols, weights;
    rets.reserve(static_cast<std::size_t>(n_pts));
    vols.reserve(static_cast<std::size_t>(n_pts));
    if (w_out) weights.reserve(static_cast<std::size_t>(n_pts) * N);

    // One power iteration for the sweep; each solve warm-started from the last.
    const double lip = 2.0 * spectral_norm(cov, N);
    bool have_warm = false;

    double d = d_far;
    for (int k = 0; k < n_pts; ++k, d *= ratio) {
        const int rc = max_sharpe_impl(mu, cov, N, mu_max - d, max_iter, tol,
                                       have_warm ? warm.data() : nullptr,
                                       lip, w.data());
        if (rc == QC_ERR_SINGULAR) continue;
        std::copy(w.begin(), w.end(), warm.begin());
        have_warm = true;

        const double r = dot(mu, w.data(), N);
        const double v =
            std::sqrt(std::max(quad_form(cov, w.data(), N, scratch.data()), 0.0));
        if (!std::isfinite(r) || !std::isfinite(v)) continue;

        rets.push_back(r);
        vols.push_back(v);
        if (w_out) weights.insert(weights.end(), w.begin(), w.end());
    }
    if (rets.empty()) return QC_ERR_NOCONVERGE;

    // Sort by volatility, then keep the upper branch only: a point that fails
    // to beat the best return at lower volatility is dominated (usually just
    // solver noise near the nose of the curve).
    std::vector<int> order(rets.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return vols[a] < vols[b]; });

    double best = -std::numeric_limits<double>::infinity();
    int written = 0;
    for (int idx : order) {
        if (rets[idx] <= best + 1e-12) continue;
        best = rets[idx];
        ret_out[written] = rets[idx];
        vol_out[written] = vols[idx];
        if (w_out)
            std::memcpy(w_out + static_cast<std::size_t>(written) * N,
                        weights.data() + static_cast<std::size_t>(idx) * N,
                        sizeof(double) * static_cast<std::size_t>(N));
        ++written;
    }
    *n_written = written;
    return QC_OK;
}

}  // extern "C"
