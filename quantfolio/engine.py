"""Backend dispatch: native quantcore if it's there, NumPy if it isn't.

Both expose the identical function set, so callers never branch on which is
live. Selection: QUANTFOLIO_ENGINE env var (native|numpy|auto), else native if
it loads, else NumPy. Asking for native explicitly and missing it raises.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from . import kernels_np as _np_kernels
from .kernels_np import (  # re-exported so callers import records from one place
    BetaResult,
    Frontier,
    MaxDrawdown,
    RiskContribution,
    VarResult,
)

__all__ = [
    "BetaResult",
    "EngineInfo",
    "Frontier",
    "MaxDrawdown",
    "RiskContribution",
    "VarResult",
    "available_backends",
    "beta",
    "correlation",
    "covariance",
    "describe",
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
    "use_backend",
]

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"

_QC_OK = 0
_QC_ERR_DOMAIN = -3

_STATUS_TEXT = {
    0: "ok",
    -1: "invalid dimensions",
    -2: "null pointer",
    -3: "argument out of domain",
    -4: "singular / degenerate covariance",
    -5: "optimiser did not converge",
}


class NativeUnavailable(RuntimeError):
    """The native library could not be loaded."""


# --------------------------------------------------------------------------- #
# ctypes plumbing
# --------------------------------------------------------------------------- #

def _lib_candidates() -> list[Path]:
    if os.name == "nt":
        names = ["quantcore.dll"]
    elif sys.platform == "darwin":
        names = ["libquantcore.dylib", "quantcore.dylib"]
    else:
        names = ["libquantcore.so", "quantcore.so"]
    return [_NATIVE_DIR / n for n in names]


def _buf(a: np.ndarray) -> ctypes.c_void_p:
    """Pointer to a float64 C-contiguous buffer. Asserted, never coerced: a
    silent copy would mean an output array that never gets written back."""
    if a.dtype != np.float64 or not a.flags["C_CONTIGUOUS"]:
        raise TypeError("expected a C-contiguous float64 array")
    return ctypes.cast(a.ctypes.data, ctypes.c_void_p)


def _opt(a: np.ndarray | None) -> ctypes.c_void_p | None:
    return None if a is None else _buf(a)


def _ro(a) -> np.ndarray:
    """Coerce an input to float64 C-contiguous (copying is fine for inputs)."""
    return np.ascontiguousarray(a, dtype=np.float64)


def _check(rc: int, fn: str, *, tolerate: tuple[int, ...] = ()) -> None:
    if rc == _QC_OK or rc in tolerate:
        return
    raise RuntimeError(
        f"quantcore.{fn} failed: {_STATUS_TEXT.get(rc, 'unknown error')} ({rc})"
    )


class NativeKernels:
    """Thin ctypes veneer over quantcore's C ABI."""

    name = "native"

    def __init__(self, lib_path: Path):
        self.path = lib_path
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind()
        self.version = self._lib.qc_version().decode("utf-8", "replace")
        self.threads = int(self._lib.qc_thread_count())
        self._smoke_test()

    # -- signatures -------------------------------------------------------- #
    def _bind(self) -> None:
        lib = self._lib
        P = ctypes.c_void_p
        N = ctypes.c_int
        D = ctypes.c_double
        U = ctypes.c_ulonglong
        PI = ctypes.POINTER(ctypes.c_int)

        lib.qc_version.restype = ctypes.c_char_p
        lib.qc_version.argtypes = []
        lib.qc_thread_count.restype = N
        lib.qc_thread_count.argtypes = []

        sigs: dict[str, list] = {
            "qc_mean": [P, N, N, P],
            "qc_covariance": [P, N, N, P],
            "qc_correlation": [P, N, N, P],
            "qc_portfolio_returns": [P, N, N, P, P],
            "qc_rolling_std": [P, N, N, N, P],
            "qc_equity_curve": [P, N, D, P],
            "qc_drawdown": [P, N, P],
            "qc_max_drawdown": [P, N, ctypes.POINTER(D), PI, PI, PI],
            "qc_hist_var": [P, N, D, ctypes.POINTER(D), ctypes.POINTER(D)],
            "qc_downside_deviation": [P, N, D, ctypes.POINTER(D)],
            "qc_beta": [P, N, N, P, P, P, P],
            "qc_risk_contribution": [P, P, N, ctypes.POINTER(D), P, P, P],
            "qc_random_portfolios": [P, P, N, N, U, D, P, P, P, P],
            "qc_min_variance": [P, N, N, D, P],
            "qc_max_sharpe": [P, P, N, D, N, D, P],
            "qc_efficient_frontier": [P, P, N, N, N, D, P, P, P, PI],
        }
        for fname, argtypes in sigs.items():
            fn = getattr(lib, fname)
            fn.argtypes = argtypes
            fn.restype = N

    def _smoke_test(self) -> None:
        """Round-trip one call so a bad build fails at import, not mid-render."""
        R = np.array([[0.01, -0.02], [0.03, 0.01], [-0.01, 0.02]], dtype=np.float64)
        out = np.empty(2, dtype=np.float64)
        _check(self._lib.qc_mean(_buf(R), 3, 2, _buf(out)), "qc_mean")
        if not np.allclose(out, R.mean(axis=0)):
            raise NativeUnavailable("native qc_mean disagreed with NumPy")

    # -- descriptive ------------------------------------------------------- #
    def mean(self, R):
        R = _ro(R)
        T, N = R.shape
        out = np.empty(N)
        _check(self._lib.qc_mean(_buf(R), T, N, _buf(out)), "qc_mean")
        return out

    def covariance(self, R):
        R = _ro(R)
        T, N = R.shape
        out = np.empty((N, N))
        _check(self._lib.qc_covariance(_buf(R), T, N, _buf(out)), "qc_covariance")
        return out

    def correlation(self, R):
        R = _ro(R)
        T, N = R.shape
        out = np.empty((N, N))
        _check(self._lib.qc_correlation(_buf(R), T, N, _buf(out)), "qc_correlation")
        return out

    def portfolio_returns(self, R, w):
        R, w = _ro(R), _ro(w)
        T, N = R.shape
        out = np.empty(T)
        _check(self._lib.qc_portfolio_returns(_buf(R), T, N, _buf(w), _buf(out)),
               "qc_portfolio_returns")
        return out

    # -- time series ------------------------------------------------------- #
    def rolling_std(self, x, win, ddof=1):
        x = _ro(x)
        T = x.size
        out = np.empty(T)
        _check(self._lib.qc_rolling_std(_buf(x), T, int(win), int(ddof), _buf(out)),
               "qc_rolling_std")
        return out

    def equity_curve(self, x, base=1.0):
        x = _ro(x)
        T = x.size
        out = np.empty(T)
        _check(self._lib.qc_equity_curve(_buf(x), T, float(base), _buf(out)),
               "qc_equity_curve")
        return out

    def drawdown(self, equity):
        equity = _ro(equity)
        T = equity.size
        out = np.empty(T)
        _check(self._lib.qc_drawdown(_buf(equity), T, _buf(out)), "qc_drawdown")
        return out

    def max_drawdown(self, equity):
        equity = _ro(equity)
        T = equity.size
        mdd = ctypes.c_double()
        pk, tr, rc_ = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        _check(self._lib.qc_max_drawdown(_buf(equity), T, ctypes.byref(mdd),
                                         ctypes.byref(pk), ctypes.byref(tr),
                                         ctypes.byref(rc_)), "qc_max_drawdown")
        return MaxDrawdown(mdd.value, pk.value, tr.value, rc_.value)

    def hist_var(self, x, conf):
        x = _ro(x)
        T = x.size
        v, c = ctypes.c_double(), ctypes.c_double()
        _check(self._lib.qc_hist_var(_buf(x), T, float(conf), ctypes.byref(v),
                                     ctypes.byref(c)), "qc_hist_var")
        return VarResult(v.value, c.value)

    def downside_deviation(self, x, mar=0.0):
        x = _ro(x)
        T = x.size
        out = ctypes.c_double()
        _check(self._lib.qc_downside_deviation(_buf(x), T, float(mar),
                                               ctypes.byref(out)),
               "qc_downside_deviation")
        return out.value

    # -- cross-sectional --------------------------------------------------- #
    def beta(self, R, b):
        R, b = _ro(R), _ro(b)
        T, N = R.shape
        be, al, r2 = np.empty(N), np.empty(N), np.empty(N)
        _check(self._lib.qc_beta(_buf(R), T, N, _buf(b), _buf(be), _buf(al),
                                 _buf(r2)), "qc_beta")
        return BetaResult(be, al, r2)

    def risk_contribution(self, w, cov):
        w, cov = _ro(w), _ro(cov)
        N = w.size
        sigma = ctypes.c_double()
        mctr, cctr, pct = np.empty(N), np.empty(N), np.empty(N)
        rc = self._lib.qc_risk_contribution(_buf(w), _buf(cov), N,
                                            ctypes.byref(sigma), _buf(mctr),
                                            _buf(cctr), _buf(pct))
        if rc == -4:  # singular: zero-variance portfolio, report zeros
            return RiskContribution(0.0, np.zeros(N), np.zeros(N), np.zeros(N))
        _check(rc, "qc_risk_contribution")
        return RiskContribution(sigma.value, mctr, cctr, pct)

    # -- mean-variance ----------------------------------------------------- #
    def random_portfolios(self, mu, cov, n_port, seed, rf, want_weights=False):
        mu, cov = _ro(mu), _ro(cov)
        N, n = mu.size, int(n_port)
        ret, vol, sharpe = np.empty(n), np.empty(n), np.empty(n)
        w = np.empty((n, N)) if want_weights else None
        _check(self._lib.qc_random_portfolios(
            _buf(mu), _buf(cov), N, n, ctypes.c_ulonglong(int(seed) & 0xFFFFFFFFFFFFFFFF),
            float(rf), _opt(w), _buf(ret), _buf(vol), _buf(sharpe)),
            "qc_random_portfolios")
        return ret, vol, sharpe, w

    def min_variance(self, cov, max_iter=5000, tol=1e-12):
        cov = _ro(cov)
        N = cov.shape[0]
        w = np.empty(N)
        # NOCONVERGE still leaves a usable best-iterate in w.
        _check(self._lib.qc_min_variance(_buf(cov), N, int(max_iter), float(tol),
                                         _buf(w)), "qc_min_variance",
               tolerate=(-5,))
        return w

    def max_sharpe(self, mu, cov, rf, max_iter=5000, tol=1e-12):
        mu, cov = _ro(mu), _ro(cov)
        N = mu.size
        w = np.empty(N)
        # DOMAIN means "no asset beats rf" -- the library fell back to minimum
        # variance, which is exactly what the NumPy path does too.
        _check(self._lib.qc_max_sharpe(_buf(mu), _buf(cov), N, float(rf),
                                       int(max_iter), float(tol), _buf(w)),
               "qc_max_sharpe", tolerate=(-3, -4, -5))
        return w

    def efficient_frontier(self, mu, cov, n_pts=60, max_iter=1500, tol=1e-10):
        mu, cov = _ro(mu), _ro(cov)
        N, n = mu.size, int(n_pts)
        ret, vol = np.empty(n), np.empty(n)
        w = np.empty((n, N))
        written = ctypes.c_int()
        _check(self._lib.qc_efficient_frontier(
            _buf(mu), _buf(cov), N, n, int(max_iter), float(tol),
            _buf(ret), _buf(vol), _buf(w), ctypes.byref(written)),
            "qc_efficient_frontier", tolerate=(-5,))
        k = written.value
        return Frontier(ret[:k].copy(), vol[:k].copy(), w[:k].copy())


class NumpyKernels:
    """Adapter giving the NumPy module the same attribute surface."""

    name = "numpy"
    version = f"numpy {np.__version__}"
    threads = 1
    path = None

    def __getattr__(self, item: str) -> Callable:
        try:
            return getattr(_np_kernels, item)
        except AttributeError as exc:      # pragma: no cover - programming error
            raise AttributeError(f"no kernel named {item!r}") from exc


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class EngineInfo:
    backend: Literal["native", "numpy"]
    label: str
    version: str
    threads: int
    detail: str

    @property
    def is_native(self) -> bool:
        return self.backend == "native"


_native: NativeKernels | None = None
_native_error: str = ""


def _try_native() -> NativeKernels | None:
    global _native, _native_error
    if _native is not None:
        return _native
    for path in _lib_candidates():
        if not path.exists():
            continue
        try:
            _native = NativeKernels(path)
            return _native
        except OSError as exc:
            _native_error = f"{path.name}: {exc}"
        except Exception as exc:
            _native_error = f"{path.name}: {type(exc).__name__}: {exc}"
    if not _native_error:
        _native_error = "no compiled library in quantfolio/_native"
    return None


_numpy_backend = NumpyKernels()
_active: NativeKernels | NumpyKernels


def use_backend(choice: Literal["auto", "native", "numpy"] = "auto") -> EngineInfo:
    """Select the backend. Returns the resulting :class:`EngineInfo`."""
    global _active
    choice = (choice or "auto").lower()          # type: ignore[assignment]

    if choice == "numpy":
        _active = _numpy_backend
    elif choice == "native":
        native = _try_native()
        if native is None:
            raise NativeUnavailable(
                f"native backend requested but unavailable -- {_native_error}. "
                "Build it with: python cpp/build.py"
            )
        _active = native
    elif choice == "auto":
        _active = _try_native() or _numpy_backend
    else:
        raise ValueError(f"unknown backend {choice!r}")

    _rebind()
    return describe()


def available_backends() -> list[str]:
    return ["numpy", "native"] if _try_native() is not None else ["numpy"]


def describe() -> EngineInfo:
    if isinstance(_active, NativeKernels):
        return EngineInfo(
            backend="native", label="C++ core", version=_active.version,
            threads=_active.threads,
            detail=f"{_active.threads} worker thread(s) · {_active.path.name}",
        )
    return EngineInfo(
        backend="numpy", label="NumPy core", version=_numpy_backend.version,
        threads=1,
        detail=_native_error or "native library not built",
    )


_KERNEL_NAMES = (
    "mean", "covariance", "correlation", "portfolio_returns",
    "rolling_std", "equity_curve", "drawdown", "max_drawdown",
    "hist_var", "downside_deviation", "beta", "risk_contribution",
    "random_portfolios", "min_variance", "max_sharpe", "efficient_frontier",
)


def _rebind() -> None:
    """Point the module-level kernel names at the active backend."""
    g = globals()
    for kname in _KERNEL_NAMES:
        g[kname] = getattr(_active, kname)


use_backend(os.environ.get("QUANTFOLIO_ENGINE", "auto"))
