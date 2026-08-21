// Cross-sectional: beta/alpha against a benchmark, Euler risk decomposition.

#include <cmath>
#include <cstddef>
#include <vector>

#include "internal/linalg.hpp"
#include "quantcore.h"

using qc::bad_dims;
using qc::symv;

extern "C" {

QC_API int qc_beta(const double* R, int T, int N, const double* b,
                   double* beta_out, double* alpha_out, double* r2_out) {
    if (!R || !b || !beta_out) return QC_ERR_NULL;
    if (bad_dims(N)) return QC_ERR_DIM;
    if (T < 2) return QC_ERR_DIM;

    double mb = 0.0;
    for (int i = 0; i < T; ++i) mb += b[i];
    mb /= static_cast<double>(T);

    double var_b = 0.0;
    for (int i = 0; i < T; ++i) {
        const double d = b[i] - mb;
        var_b += d * d;
    }
    if (!(var_b > 0.0)) return QC_ERR_SINGULAR;

    std::vector<double> mean(N, 0.0);
    qc_mean(R, T, N, mean.data());

    std::vector<double> cov_jb(N, 0.0), var_j(N, 0.0);
    for (int i = 0; i < T; ++i) {
        const double* row = R + static_cast<std::size_t>(i) * N;
        const double db = b[i] - mb;
        for (int j = 0; j < N; ++j) {
            const double dj = row[j] - mean[j];
            cov_jb[j] += dj * db;
            var_j[j] += dj * dj;
        }
    }

    for (int j = 0; j < N; ++j) {
        const double beta = cov_jb[j] / var_b;
        beta_out[j] = beta;
        if (alpha_out) alpha_out[j] = mean[j] - beta * mb;
        if (r2_out) {
            const double den = var_j[j] * var_b;
            r2_out[j] = (den > 0.0) ? (cov_jb[j] * cov_jb[j]) / den : 0.0;
        }
    }
    return QC_OK;
}

// sigma = sqrt(w'Sw); mctr = Sw/sigma; cctr = w*mctr; pct = cctr/sigma.
QC_API int qc_risk_contribution(const double* w, const double* cov, int N,
                                double* sigma_out, double* mctr, double* cctr,
                                double* pct) {
    if (!w || !cov) return QC_ERR_NULL;
    if (bad_dims(N)) return QC_ERR_DIM;

    std::vector<double> sw(N);
    symv(cov, w, N, sw.data());

    double var = 0.0;
    for (int i = 0; i < N; ++i) var += w[i] * sw[i];

    const double sigma = std::sqrt(std::max(var, 0.0));
    if (sigma_out) *sigma_out = sigma;
    if (!(sigma > 0.0)) return QC_ERR_SINGULAR;

    for (int i = 0; i < N; ++i) {
        const double m = sw[i] / sigma;
        const double c = w[i] * m;
        if (mctr) mctr[i] = m;
        if (cctr) cctr[i] = c;
        if (pct) pct[i] = c / sigma;
    }
    return QC_OK;
}

}  // extern "C"
