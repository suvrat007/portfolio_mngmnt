// Descriptive statistics: means, covariance, correlation, portfolio returns.

#include <cmath>
#include <cstddef>
#include <vector>

#include "internal/linalg.hpp"
#include "quantcore.h"

using qc::bad_dims;

extern "C" {

QC_API int qc_mean(const double* R, int T, int N, double* out) {
    if (!R || !out) return QC_ERR_NULL;
    if (bad_dims(T) || bad_dims(N)) return QC_ERR_DIM;

    for (int j = 0; j < N; ++j) out[j] = 0.0;
    for (int i = 0; i < T; ++i) {
        const double* row = R + static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) out[j] += row[j];
    }
    for (int j = 0; j < N; ++j) out[j] /= static_cast<double>(T);
    return QC_OK;
}

QC_API int qc_covariance(const double* R, int T, int N, double* out) {
    if (!R || !out) return QC_ERR_NULL;
    if (bad_dims(N)) return QC_ERR_DIM;
    if (T < 2) return QC_ERR_DIM;   // ddof=1 needs two observations

    std::vector<double> mean(N, 0.0);
    qc_mean(R, T, N, mean.data());

    for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b) out[static_cast<std::size_t>(a) * N + b] = 0.0;

    // Accumulate the upper triangle on centred rows, then mirror.
    std::vector<double> dev(N);
    for (int i = 0; i < T; ++i) {
        const double* row = R + static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) dev[j] = row[j] - mean[j];
        for (int a = 0; a < N; ++a) {
            const double da = dev[a];
            double* orow = out + static_cast<std::size_t>(a) * N;
            for (int b = a; b < N; ++b) orow[b] += da * dev[b];
        }
    }
    const double inv = 1.0 / static_cast<double>(T - 1);
    for (int a = 0; a < N; ++a) {
        for (int b = a; b < N; ++b) {
            const double v = out[static_cast<std::size_t>(a) * N + b] * inv;
            out[static_cast<std::size_t>(a) * N + b] = v;
            out[static_cast<std::size_t>(b) * N + a] = v;
        }
    }
    return QC_OK;
}

QC_API int qc_correlation(const double* R, int T, int N, double* out) {
    const int rc = qc_covariance(R, T, N, out);
    if (rc != QC_OK) return rc;

    std::vector<double> sd(N);
    for (int i = 0; i < N; ++i)
        sd[i] = std::sqrt(std::max(out[static_cast<std::size_t>(i) * N + i], 0.0));

    for (int a = 0; a < N; ++a) {
        for (int b = 0; b < N; ++b) {
            const double d = sd[a] * sd[b];
            double& cell = out[static_cast<std::size_t>(a) * N + b];
            cell = (d > 0.0) ? cell / d : (a == b ? 1.0 : 0.0);
        }
        out[static_cast<std::size_t>(a) * N + a] = 1.0;
    }
    return QC_OK;
}

QC_API int qc_portfolio_returns(const double* R, int T, int N, const double* w,
                                double* out) {
    if (!R || !w || !out) return QC_ERR_NULL;
    if (bad_dims(T) || bad_dims(N)) return QC_ERR_DIM;

    for (int i = 0; i < T; ++i) {
        const double* row = R + static_cast<std::size_t>(i) * N;
        double acc = 0.0;
        for (int j = 0; j < N; ++j) acc += row[j] * w[j];
        out[i] = acc;
    }
    return QC_OK;
}

}  // extern "C"
