// Time-series risk: rolling volatility, equity curves, drawdown, VaR.

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "internal/linalg.hpp"
#include "quantcore.h"

using qc::bad_dims;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// numpy.quantile(method="linear") on an ascending array. Reproduced exactly so
// the native and NumPy engines report the same VaR; tests/test_parity.py pins it.
double quantile_sorted_linear(const std::vector<double>& s, double q) {
    const int n = static_cast<int>(s.size());
    if (n == 0) return kNaN;
    if (n == 1) return s[0];

    const double h = q * static_cast<double>(n - 1);
    const double fl = std::floor(h);
    int lo = static_cast<int>(fl);
    if (lo < 0) lo = 0;
    if (lo >= n - 1) return s[n - 1];
    return s[lo] + (h - fl) * (s[lo + 1] - s[lo]);
}

}  // namespace

extern "C" {

QC_API int qc_rolling_std(const double* x, int T, int win, int ddof, double* out) {
    if (!x || !out) return QC_ERR_NULL;
    if (bad_dims(T) || bad_dims(win)) return QC_ERR_DIM;
    if (win > T) return QC_ERR_DIM;
    if (ddof < 0 || ddof >= win) return QC_ERR_DOMAIN;

    // Centring is mathematically a no-op (variance is translation-invariant)
    // but keeps the sliding sum-of-squares from cancelling away its digits.
    double gmean = 0.0;
    for (int i = 0; i < T; ++i) gmean += x[i];
    gmean /= static_cast<double>(T);

    for (int i = 0; i < win - 1 && i < T; ++i) out[i] = kNaN;

    double s = 0.0, s2 = 0.0;
    for (int i = 0; i < win; ++i) {
        const double c = x[i] - gmean;
        s += c;
        s2 += c * c;
    }
    const double denom = static_cast<double>(win - ddof);
    const double wd = static_cast<double>(win);

    auto emit = [&](int idx) {
        const double var = (s2 - (s * s) / wd) / denom;
        out[idx] = std::sqrt(std::max(var, 0.0));
    };
    emit(win - 1);

    for (int i = win; i < T; ++i) {
        const double add = x[i] - gmean;
        const double drop = x[i - win] - gmean;
        s += add - drop;
        s2 += add * add - drop * drop;
        emit(i);
    }
    return QC_OK;
}

QC_API int qc_equity_curve(const double* x, int T, double base, double* out) {
    if (!x || !out) return QC_ERR_NULL;
    if (bad_dims(T)) return QC_ERR_DIM;

    double acc = base;
    for (int i = 0; i < T; ++i) {
        acc *= (1.0 + x[i]);
        out[i] = acc;
    }
    return QC_OK;
}

QC_API int qc_drawdown(const double* equity, int T, double* out) {
    if (!equity || !out) return QC_ERR_NULL;
    if (bad_dims(T)) return QC_ERR_DIM;

    double peak = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < T; ++i) {
        if (equity[i] > peak) peak = equity[i];
        out[i] = (peak > 0.0) ? (equity[i] / peak - 1.0) : 0.0;
    }
    return QC_OK;
}

QC_API int qc_max_drawdown(const double* equity, int T, double* mdd,
                           int* peak_idx, int* trough_idx, int* recov_idx) {
    if (!equity || !mdd) return QC_ERR_NULL;
    if (bad_dims(T)) return QC_ERR_DIM;

    double peak = equity[0];
    int peak_i = 0, best_peak = 0, best_trough = 0;
    double worst = 0.0;

    for (int i = 0; i < T; ++i) {
        if (equity[i] > peak) { peak = equity[i]; peak_i = i; }
        const double dd = (peak > 0.0) ? (equity[i] / peak - 1.0) : 0.0;
        if (dd < worst) { worst = dd; best_peak = peak_i; best_trough = i; }
    }

    *mdd = worst;
    if (peak_idx) *peak_idx = best_peak;
    if (trough_idx) *trough_idx = best_trough;
    if (recov_idx) {
        *recov_idx = -1;
        const double target = equity[best_peak];
        for (int i = best_trough; i < T; ++i)
            if (equity[i] >= target) { *recov_idx = i; break; }
    }
    return QC_OK;
}

QC_API int qc_hist_var(const double* x, int T, double conf, double* var_out,
                       double* cvar_out) {
    if (!x || !var_out) return QC_ERR_NULL;
    if (bad_dims(T)) return QC_ERR_DIM;
    if (!(conf > 0.0 && conf < 1.0)) return QC_ERR_DOMAIN;

    std::vector<double> s(x, x + T);
    std::sort(s.begin(), s.end());

    const double q = quantile_sorted_linear(s, 1.0 - conf);
    *var_out = -q;   // reported as a positive loss

    if (cvar_out) {
        double acc = 0.0;
        int cnt = 0;
        for (int i = 0; i < T; ++i)
            if (s[i] <= q) { acc += s[i]; ++cnt; }
        *cvar_out = (cnt > 0) ? -(acc / static_cast<double>(cnt)) : -q;
    }
    return QC_OK;
}

QC_API int qc_downside_deviation(const double* x, int T, double mar, double* out) {
    if (!x || !out) return QC_ERR_NULL;
    if (bad_dims(T)) return QC_ERR_DIM;

    double acc = 0.0;
    for (int i = 0; i < T; ++i) {
        const double d = std::min(x[i] - mar, 0.0);
        acc += d * d;
    }
    // Full-sample denominator, per Sortino's original formulation.
    *out = std::sqrt(acc / static_cast<double>(T));
    return QC_OK;
}

}  // extern "C"
