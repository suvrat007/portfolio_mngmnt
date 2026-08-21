"""Vectorised NumPy kernels -- the reference implementation and the fallback.

Mirrors the C++ core function for function. The one deliberate difference is
the Monte-Carlo cloud: C++ draws from xoshiro256++, NumPy from PCG64, so the
individual points differ while the distribution does not.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "BACKEND_NAME",
    "BetaResult",
    "Frontier",
    "MaxDrawdown",
    "RiskContribution",
    "VarResult",
    "beta",
    "correlation",
    "covariance",
    "downside_deviation",
    "drawdown",
    "efficient_frontier",
    "equity_curve",
    "hist_var",
    "max_drawdown",
    "max_sharpe",
    "mean",
    "min_variance",
    "portfolio_returns",
    "random_portfolios",
    "risk_contribution",
    "rolling_std",
]

BACKEND_NAME = "numpy"


# --------------------------------------------------------------------------- #
# Result records
# --------------------------------------------------------------------------- #

class MaxDrawdown(NamedTuple):
    depth: float           # most negative drawdown, <= 0
    peak_idx: int
    trough_idx: int
    recovery_idx: int      # -1 when never recovered


class VarResult(NamedTuple):
    var: float             # positive loss magnitude
    cvar: float            # expected shortfall, positive


class BetaResult(NamedTuple):
    beta: np.ndarray
    alpha: np.ndarray      # per-period Jensen's alpha
    r2: np.ndarray


class RiskContribution(NamedTuple):
    sigma: float
    mctr: np.ndarray       # marginal contribution to risk
    cctr: np.ndarray       # component contribution (sums to sigma)
    pct: np.ndarray        # share of total risk (sums to 1)


class Frontier(NamedTuple):
    ret: np.ndarray
    vol: np.ndarray
    weights: np.ndarray    # (n_points, n_assets)


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Descriptive
# --------------------------------------------------------------------------- #

def mean(R: np.ndarray) -> np.ndarray:
    return _f64(R).mean(axis=0)


def covariance(R: np.ndarray) -> np.ndarray:
    return np.cov(_f64(R), rowvar=False, ddof=1).reshape(R.shape[1], R.shape[1])


def correlation(R: np.ndarray) -> np.ndarray:
    cov = covariance(R)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    denom = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0.0, cov / denom, 0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def portfolio_returns(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    return _f64(R) @ _f64(w)


# --------------------------------------------------------------------------- #
# Time series
# --------------------------------------------------------------------------- #

def rolling_std(x: np.ndarray, win: int, ddof: int = 1) -> np.ndarray:
    x = _f64(x)
    T = x.size
    if win <= 0 or win > T:
        raise ValueError(f"window {win} outside 1..{T}")
    if not 0 <= ddof < win:
        raise ValueError(f"ddof {ddof} outside 0..{win - 1}")

    # Centring is a no-op mathematically (variance is translation-invariant)
    # but it keeps the C++ sliding-sum path numerically honest, so we mirror it
    # here to keep the two implementations comparable.
    xc = x - x.mean()
    out = np.full(T, np.nan)
    out[win - 1:] = sliding_window_view(xc, win).std(axis=1, ddof=ddof)
    return out


def equity_curve(x: np.ndarray, base: float = 1.0) -> np.ndarray:
    return base * np.cumprod(1.0 + _f64(x))


def drawdown(equity: np.ndarray) -> np.ndarray:
    equity = _f64(equity)
    peak = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(peak > 0.0, equity / peak - 1.0, 0.0)


def max_drawdown(equity: np.ndarray) -> MaxDrawdown:
    equity = _f64(equity)
    dd = drawdown(equity)

    trough = int(np.argmin(dd))
    depth = float(dd[trough])
    # The peak that produced the trough: last index at/below trough where the
    # running max was actually set.
    peak_idx = int(np.argmax(equity[: trough + 1])) if trough >= 0 else 0

    recovery = -1
    target = equity[peak_idx]
    after = np.nonzero(equity[trough:] >= target)[0]
    if after.size:
        recovery = int(trough + after[0])

    return MaxDrawdown(depth, peak_idx, trough, recovery)


def hist_var(x: np.ndarray, conf: float) -> VarResult:
    x = _f64(x)
    if not 0.0 < conf < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    q = float(np.quantile(x, 1.0 - conf))
    tail = x[x <= q]
    cvar = -float(tail.mean()) if tail.size else -q
    return VarResult(var=-q, cvar=cvar)


def downside_deviation(x: np.ndarray, mar: float = 0.0) -> float:
    d = np.minimum(_f64(x) - mar, 0.0)
    return float(np.sqrt(np.mean(d * d)))


# --------------------------------------------------------------------------- #
# Cross-sectional
# --------------------------------------------------------------------------- #

def beta(R: np.ndarray, b: np.ndarray) -> BetaResult:
    R, b = _f64(R), _f64(b)
    T = b.size
    if T < 2:
        raise ValueError("need at least two observations")

    mb = b.mean()
    db = b - mb
    var_b = float(db @ db)
    if var_b <= 0.0:
        raise ValueError("benchmark has zero variance")

    dR = R - R.mean(axis=0)
    cov_jb = dR.T @ db                       # (N,)
    var_j = np.einsum("tj,tj->j", dR, dR)    # (N,)

    beta_ = cov_jb / var_b
    alpha = R.mean(axis=0) - beta_ * mb
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(var_j > 0.0, cov_jb**2 / (var_j * var_b), 0.0)
    return BetaResult(beta_, alpha, r2)


def risk_contribution(w: np.ndarray, cov: np.ndarray) -> RiskContribution:
    w, cov = _f64(w), _f64(cov)
    sw = cov @ w
    sigma = float(np.sqrt(max(float(w @ sw), 0.0)))
    if sigma <= 0.0:
        n = w.size
        return RiskContribution(0.0, np.zeros(n), np.zeros(n), np.zeros(n))
    mctr = sw / sigma
    cctr = w * mctr
    return RiskContribution(sigma, mctr, cctr, cctr / sigma)


# --------------------------------------------------------------------------- #
# Projections and the FISTA solver (mirrors cpp/internal/solver.hpp)
# --------------------------------------------------------------------------- #

def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto {w >= 0, sum w = 1} -- Duchi (2008)."""
    n = v.size
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    idx = np.arange(1, n + 1)
    cond = u - (css - 1.0) / idx > 0
    rho = int(np.nonzero(cond)[0][-1]) if cond.any() else 0
    theta = (css[rho] - 1.0) / (rho + 1)
    return np.maximum(v - theta, 0.0)


def _project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """Projection onto {0 <= w <= cap, sum w = 1}.

    w_i(theta) = clip(v_i - theta, 0, cap) and sum w is non-increasing in
    theta, so one bisection finds it. Unlike the scaled-simplex projection this
    is not in an inner loop hot enough to need the closed form -- ~60 halvings
    of an O(N) evaluation, once per FISTA step.

    A cap below 1/N makes the set empty; the caller is expected to have
    clamped it, but we fall back to equal weight rather than diverge.
    """
    n = v.size
    if cap >= 1.0:
        return _project_simplex(v)
    if cap * n < 1.0 - 1e-12:
        return np.full(n, 1.0 / n)

    lo = float(v.min() - cap - 1.0)
    hi = float(v.max() + 1.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.clip(v - mid, 0.0, cap).sum() > 1.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * (1.0 + abs(hi)):
            break
    return np.clip(v - 0.5 * (lo + hi), 0.0, cap)


def _project_scaled_simplex(v: np.ndarray, c: np.ndarray) -> np.ndarray | None:
    """Exact projection onto {y >= 0, c'y = 1}; None when the set is empty.

    KKT gives y_i(lam) = max(0, v_i - lam*c_i), so this is rooting
    g(lam) = c'y(lam) - 1. g is piecewise linear with breakpoints at v_i/c_i;
    sort them and the root on each interval is direct. O(N log N), no iteration
    -- it runs inside every FISTA step, where a bisection dominated the solve.
    """
    if not np.any(c > 0.0):
        return None

    nz = c != 0.0
    cn, vn = c[nz], v[nz]
    if cn.size == 0:
        return None

    order = np.argsort(vn / cn, kind="stable")
    s = (vn / cn)[order]
    cs, vs = cn[order], vn[order]

    positive = cs > 0.0
    cv, c2 = cs * vs, cs * cs

    # On the interval (s[k-1], s[k]): a coordinate with c>0 is active when it
    # sits at sorted position >= k, one with c<0 when it sits at position < k.
    suffix_a = np.concatenate((np.cumsum((cv * positive)[::-1])[::-1], [0.0]))
    suffix_b = np.concatenate((np.cumsum((c2 * positive)[::-1])[::-1], [0.0]))
    prefix_a = np.concatenate(([0.0], np.cumsum(cv * ~positive)))
    prefix_b = np.concatenate(([0.0], np.cumsum(c2 * ~positive)))

    a = suffix_a + prefix_a
    b = suffix_b + prefix_b

    lo = np.concatenate(([-np.inf], s))
    hi = np.concatenate((s, [np.inf]))

    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(b > 0.0, (a - 1.0) / b, np.inf)

    # A tolerance on the interval test: the root can land a rounding error
    # outside the bracket it belongs to.
    span = np.maximum(np.abs(lam), 1.0) * 1e-12
    hit = np.nonzero((b > 0.0) & (lam >= lo - span) & (lam <= hi + span))[0]
    if hit.size == 0:
        return None
    return np.maximum(0.0, v - float(lam[hit[0]]) * c)


_CHECK_EVERY = 10
_FTOL = 1e-14   # a couple of ulps above double epsilon


def _fista_quadratic(S: np.ndarray, w0: np.ndarray, project, max_iter: int,
                     tol: float, lip: float | None = None) -> np.ndarray:
    """Minimise w'Sw over the set defined by `project`, with adaptive restart.

    Convergence is declared on the objective, not the iterate. The step norm
    plateaus at a nonzero floor because a restart leaves `w` unchanged, and the
    fixed-point residual plateaus at ~step times the gradient's rounding error;
    both ran every solve to `max_iter` having converged in ~200 iterations.

    `lip` (2 * spectral norm of S) may be supplied to skip an SVD per call.
    """
    w = w0.copy()
    z = w.copy()

    if lip is None:
        lip = 2.0 * float(np.linalg.norm(S, 2))
    step = 0.98 / lip if lip > 0.0 else 1.0

    t = 1.0
    f_prev = float(w @ S @ w)
    f_ref = f_prev

    for it in range(max_iter):
        w_new = project(z - step * 2.0 * (S @ z))
        f_new = float(w_new @ S @ w_new)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))

        if f_new > f_prev:
            z, t = w.copy(), 1.0        # restart: momentum overshot
        else:
            z = w_new + ((t - 1.0) / t_new) * (w_new - w)
            t = t_new
            w, f_prev = w_new, f_new

        if it % _CHECK_EVERY == _CHECK_EVERY - 1:
            scale = max(abs(f_prev), 1e-300)
            if (f_ref - f_prev) <= _FTOL * scale:
                break
            f_ref = f_prev
            # A clean solve can still satisfy the strict residual test.
            if tol > 0.0:
                resid = float(np.linalg.norm(
                    w - project(w - step * 2.0 * (S @ w))))
                if resid < tol:
                    break
    return w


# --------------------------------------------------------------------------- #
# Mean-variance engine
# --------------------------------------------------------------------------- #

def random_portfolios(mu: np.ndarray, cov: np.ndarray, n_port: int,
                      seed: int, rf: float, want_weights: bool = False):
    """Uniform sample of long-only, fully-invested portfolios.

    Normalised Exp(1) draws give a true Dirichlet(1,...,1); normalising uniform
    draws would bunch the cloud near equal weights.
    """
    mu, cov = _f64(mu), _f64(cov)
    n_assets = mu.size
    rng = np.random.default_rng(seed)

    e = rng.exponential(size=(n_port, n_assets))
    w = e / e.sum(axis=1, keepdims=True)

    ret = w @ mu
    var = np.einsum("ij,jk,ik->i", w, cov, w, optimize=True)
    vol = np.sqrt(np.clip(var, 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(vol > 0.0, (ret - rf) / vol, 0.0)

    return ret, vol, sharpe, (w if want_weights else None)


def min_variance(cov: np.ndarray, max_iter: int = 5000, tol: float = 1e-12,
                 w_init: np.ndarray | None = None,
                 lip: float | None = None,
                 max_weight: float = 1.0) -> np.ndarray:
    cov = _f64(cov)
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)

    cap = float(max(max_weight, 1.0 / n))     # below 1/N the set is empty
    project = (_project_simplex if cap >= 1.0
               else lambda v: _project_capped_simplex(v, cap))

    w0 = np.full(n, 1.0 / n) if w_init is None else project(_f64(w_init))
    return _fista_quadratic(cov, w0, project, max_iter, tol, lip)


def _max_sharpe_capped(mu: np.ndarray, cov: np.ndarray, rf: float, cap: float,
                       max_iter: int, tol: float) -> np.ndarray:
    """Capped tangency portfolio by projected gradient ascent on the Sharpe
    ratio itself.

    The homogenising substitution used in the uncapped case does not survive a
    cap: w_i <= cap becomes y_i <= cap * sum(y), which is not a box constraint
    on y and has no closed-form projection. So this optimises the ratio
    directly with a backtracking line search, started from several points and
    keeping the best. Sharpe is not concave, hence the multi-start; the test
    suite pins the result against SLSQP.
    """
    n = mu.size
    excess = mu - rf

    def sharpe(w):
        var = float(w @ cov @ w)
        return float((w @ excess) / np.sqrt(var)) if var > 0 else -np.inf

    def grad(w):
        sw = cov @ w
        var = float(w @ sw)
        if var <= 0:
            return np.zeros(n)
        sig = np.sqrt(var)
        return excess / sig - float(w @ excess) * sw / (sig ** 3)

    starts = [np.full(n, 1.0 / n),
              _project_capped_simplex(np.maximum(excess, 0.0), cap),
              min_variance(cov, 2000, tol, max_weight=cap)]

    best_w, best_s = None, -np.inf
    for w in starts:
        w = _project_capped_simplex(np.asarray(w, dtype=np.float64), cap)
        step = 1.0
        cur = sharpe(w)
        for _ in range(max_iter):
            g = grad(w)
            improved = False
            for _ in range(40):                      # backtracking
                cand = _project_capped_simplex(w + step * g, cap)
                val = sharpe(cand)
                if val > cur + 1e-15:
                    w, cur, improved = cand, val, True
                    step *= 1.6
                    break
                step *= 0.5
            if not improved:
                break
        if cur > best_s:
            best_w, best_s = w, cur

    return best_w if best_w is not None else np.full(n, 1.0 / n)


def max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float,
               max_iter: int = 5000, tol: float = 1e-12,
               w_init: np.ndarray | None = None,
               lip: float | None = None,
               max_weight: float = 1.0) -> np.ndarray:
    """Long-only tangency portfolio.

    Homogenising substitution: minimise y'Sy over {y >= 0, (mu-rf)'y = 1}, then
    rescale w = y/sum(y) -- a convex QP instead of a non-convex ratio. Falls
    back to minimum variance when no asset out-earns `rf`.
    """
    mu, cov = _f64(mu), _f64(cov)
    n = mu.size
    cap = float(max(max_weight, 1.0 / n))
    c = mu - rf
    if not np.any(c > 0.0):
        return min_variance(cov, max_iter, tol, lip=lip, max_weight=cap)
    if cap < 1.0:
        return _max_sharpe_capped(mu, cov, rf, cap, min(max_iter, 400), tol)

    # Warm start: rescale the supplied portfolio onto the hyperplane c'y = 1.
    # Along the frontier sweep consecutive solutions sit close together, and
    # starting from the neighbour cuts the iteration count by roughly an order
    # of magnitude versus restarting from equal weight each time.
    y0 = np.full(n, 1.0 / n) if w_init is None else np.maximum(_f64(w_init), 0.0)
    denom = float(c @ y0)
    if abs(denom) > 1e-300:
        y0 = y0 / denom
    projected = _project_scaled_simplex(y0, c)
    if projected is not None:
        y0 = projected

    def project(v):
        p = _project_scaled_simplex(v, c)
        return _project_simplex(v) if p is None else p

    y = _fista_quadratic(cov, y0, project, max_iter, tol, lip)
    s = float(y.sum())
    if not np.isfinite(s) or s <= 1e-300:
        return min_variance(cov, max_iter, tol, lip=lip)
    return _project_simplex(y / s)


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, n_pts: int = 60,
                       max_iter: int = 1500, tol: float = 1e-10) -> Frontier:
    """Frontier traced as the locus of tangency portfolios over a swept rf.

    Every rf below the highest expected return has a tangency portfolio, and
    the union of them is the efficient frontier -- one solver, already ordered,
    no second equality constraint. Geometric spacing in (mu_max - rf) puts the
    samples where the curvature is; each solve warm-starts from the last.
    """
    mu, cov = _f64(mu), _f64(cov)
    mu_max, mu_min = float(mu.max()), float(mu.min())
    spread = max(mu_max - mu_min, 1e-6)

    d_far, d_near = spread * 50.0, spread * 5e-4
    ratio = (d_near / d_far) ** (1.0 / max(n_pts - 1, 1))
    offsets = d_far * ratio ** np.arange(n_pts)

    lip = 2.0 * float(np.linalg.norm(cov, 2))

    rets, vols, weights = [], [], []
    warm: np.ndarray | None = None
    for d in offsets:
        w = max_sharpe(mu, cov, mu_max - float(d), max_iter, tol,
                       w_init=warm, lip=lip)
        warm = w
        r = float(w @ mu)
        v = float(np.sqrt(max(float(w @ cov @ w), 0.0)))
        if np.isfinite(r) and np.isfinite(v):
            rets.append(r)
            vols.append(v)
            weights.append(w)

    if not rets:
        empty = np.empty(0)
        return Frontier(empty, empty, np.empty((0, mu.size)))

    rets = np.asarray(rets)
    vols = np.asarray(vols)
    weights = np.asarray(weights)

    # Keep only the upper branch: a point that fails to beat the best return
    # seen at lower volatility is dominated (usually just solver noise near the
    # nose of the curve).
    order = np.argsort(vols, kind="stable")
    keep, best = [], -np.inf
    for i in order:
        if rets[i] > best + 1e-12:
            best = rets[i]
            keep.append(i)
    keep = np.asarray(keep, dtype=int)
    return Frontier(rets[keep], vols[keep], weights[keep])
