// Small dense linear algebra. N is the asset count -- tens, not thousands --
// so plain loops beat any blocking cleverness.

#ifndef QC_INTERNAL_LINALG_HPP
#define QC_INTERNAL_LINALG_HPP

#include <cmath>
#include <cstddef>
#include <vector>

namespace qc {

// y = S x, with S symmetric N x N row-major.
inline void symv(const double* S, const double* x, int N, double* y) {
    for (int i = 0; i < N; ++i) {
        const double* row = S + static_cast<std::size_t>(i) * N;
        double acc = 0.0;
        for (int j = 0; j < N; ++j) acc += row[j] * x[j];
        y[i] = acc;
    }
}

inline double dot(const double* a, const double* b, int N) {
    double acc = 0.0;
    for (int i = 0; i < N; ++i) acc += a[i] * b[i];
    return acc;
}

// x' S x, routed through symv so the two always agree.
inline double quad_form(const double* S, const double* x, int N, double* scratch) {
    symv(S, x, N, scratch);
    double acc = 0.0;
    for (int i = 0; i < N; ++i) acc += x[i] * scratch[i];
    return acc;
}

// Spectral norm of a symmetric PSD matrix by power iteration. Only used to
// pick the gradient step, so a few digits suffice.
inline double spectral_norm(const double* S, int N, int iters = 64) {
    std::vector<double> v(N, 1.0 / std::sqrt(static_cast<double>(N)));
    std::vector<double> w(N);
    double lambda = 0.0;
    for (int it = 0; it < iters; ++it) {
        symv(S, v.data(), N, w.data());
        const double nrm = std::sqrt(dot(w.data(), w.data(), N));
        if (!(nrm > 0.0) || !std::isfinite(nrm)) return 0.0;
        for (int i = 0; i < N; ++i) v[i] = w[i] / nrm;
        lambda = nrm;
    }
    return lambda;
}

inline bool bad_dims(int a) { return a <= 0; }

}  // namespace qc

#endif  // QC_INTERNAL_LINALG_HPP
