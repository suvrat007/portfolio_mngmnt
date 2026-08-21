// quantcore.h -- public C ABI. Bound from Python with ctypes; no pybind11.
//
// Conventions:
//   Matrices are row-major and dense: R[i * N + j] is asset j at observation i.
//   Callers own all memory; every `out` pointer must already be sized.
//   Return value is a QC_* status code; QC_OK (0) means success.
//   Returns are simple period returns; annualisation is the caller's job.
//
// Implementation is split by feature: stats.cpp, timeseries.cpp, factor.cpp,
// frontier.cpp, build_info.cpp.

#ifndef QUANTCORE_H
#define QUANTCORE_H

#if defined(_WIN32)
#  define QC_API __declspec(dllexport)
#else
#  define QC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// -- status codes ---------------------------------------------------------

#define QC_OK               0
#define QC_ERR_DIM         -1   // non-positive or inconsistent dimensions
#define QC_ERR_NULL        -2   // required pointer was NULL
#define QC_ERR_DOMAIN      -3   // argument outside its valid range
#define QC_ERR_SINGULAR    -4   // degenerate covariance / zero variance
#define QC_ERR_NOCONVERGE  -5   // optimiser hit its iteration budget

// -- build_info.cpp -------------------------------------------------------

// "quantcore <ver> (<compiler>, C++17)".
QC_API const char* qc_version(void);

// Worker threads the Monte-Carlo engine will use.
QC_API int qc_thread_count(void);

// -- stats.cpp ------------------------------------------------------------

// Column means of R (T x N) -> out[N].
QC_API int qc_mean(const double* R, int T, int N, double* out);

// Sample covariance (ddof=1) of R (T x N) -> out[N*N].
QC_API int qc_covariance(const double* R, int T, int N, double* out);

// Pearson correlation of R (T x N) -> out[N*N].
QC_API int qc_correlation(const double* R, int T, int N, double* out);

// Portfolio return series: R (T x N) . w[N] -> out[T].
QC_API int qc_portfolio_returns(const double* R, int T, int N,
                                const double* w, double* out);

// -- timeseries.cpp -------------------------------------------------------

// Trailing-window std of x[T]; out[0 .. win-2] are NaN. O(T).
QC_API int qc_rolling_std(const double* x, int T, int win, int ddof, double* out);

// Compounded equity curve: out[i] = base * prod(1 + x[0..i]).
QC_API int qc_equity_curve(const double* x, int T, double base, double* out);

// Drawdown series from an equity curve: out[i] = eq[i]/runmax(eq)[i] - 1.
QC_API int qc_max_drawdown(const double* equity, int T, double* mdd,
                           int* peak_idx, int* trough_idx, int* recov_idx);

// Underwater curve, values in (-1, 0].
QC_API int qc_drawdown(const double* equity, int T, double* out);

// Historical VaR and Expected Shortfall at `conf`, both positive losses.
// Quantile matches numpy.quantile(method="linear") exactly.
QC_API int qc_hist_var(const double* x, int T, double conf,
                       double* var_out, double* cvar_out);

// Downside deviation about `mar`: sqrt(mean(min(x - mar, 0)^2)).
QC_API int qc_downside_deviation(const double* x, int T, double mar, double* out);

// -- factor.cpp -----------------------------------------------------------

// OLS beta, per-period Jensen's alpha and R^2 of each column of R vs b[T].
// `alpha_out` and `r2_out` may be NULL.
QC_API int qc_beta(const double* R, int T, int N, const double* b,
                   double* beta_out, double* alpha_out, double* r2_out);

// Euler risk decomposition; mctr/cctr/pct and sigma_out may each be NULL.
QC_API int qc_risk_contribution(const double* w, const double* cov, int N,
                                double* sigma_out, double* mctr,
                                double* cctr, double* pct);

// -- frontier.cpp ---------------------------------------------------------

// Monte-Carlo cloud of long-only portfolios, uniform on the simplex.
// Depends on `seed` alone, not on thread count. `w_out`/`sharpe_out` may be NULL.
QC_API int qc_random_portfolios(const double* mu, const double* cov, int N,
                                int n_port, unsigned long long seed, double rf,
                                double* w_out, double* ret_out,
                                double* vol_out, double* sharpe_out);

// Long-only global minimum-variance portfolio.
QC_API int qc_min_variance(const double* cov, int N, int max_iter, double tol,
                           double* w_out);

// Long-only tangency portfolio. Returns QC_ERR_DOMAIN and falls back to
// minimum variance when no asset out-earns `rf`.
QC_API int qc_max_sharpe(const double* mu, const double* cov, int N, double rf,
                         int max_iter, double tol, double* w_out);

// Efficient frontier as a locus of tangency portfolios over a swept rf.
// Writes up to n_pts (ret, vol) pairs ascending in volatility; count in
// *n_written. `w_out`, if given, must hold n_pts x N.
QC_API int qc_efficient_frontier(const double* mu, const double* cov, int N,
                                 int n_pts, int max_iter, double tol,
                                 double* ret_out, double* vol_out,
                                 double* w_out, int* n_written);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // QUANTCORE_H
