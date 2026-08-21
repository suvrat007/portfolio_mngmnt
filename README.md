# Quantfolio

Portfolio risk and mean-variance analytics for NSE-listed equities. A single
Streamlit page: type in tickers and weights, get performance, tail risk,
holdings decomposition and an efficient frontier.

The numerically heavy parts — the Monte-Carlo simplex sampler, the convex
optimisers behind the frontier, the O(T) rolling statistics — are written in
C++ behind a plain C ABI. The app runs without them, on vectorised NumPy
kernels that mirror the same API, and tells you in the header which engine is
live.

![Efficient frontier](docs/screenshots/04-frontier.png)

---

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

That's it — the app works immediately on the NumPy engine.

To build the native core (optional, faster):

```bash
python cpp/build.py --check    # what would it use?
python cpp/build.py            # build it
```

**Deploying it?** See [docs/deployment.md](docs/deployment.md). Short version:
Streamlit Community Cloud for a free public link, or the included `Dockerfile`
on any container host if you want the C++ core live too. Not Vercel — Streamlit
needs a persistent WebSocket, which serverless does not provide.

---

## What's on the page

**1 · Portfolio Overview** — total and annualised return, annualised
volatility, Sharpe, Sortino and maximum drawdown as stat tiles; cumulative
return against the benchmark, both rebased to 0% so a single axis is honest;
allocation donut with Calmar and portfolio beta.

**2 · Risk Analysis** — historical VaR and CVaR at a selectable confidence,
daily and monthly; the underwater (drawdown) curve with the worst decline
annotated; rolling annualised volatility against the benchmark; and the daily
return distribution the VaR is actually a quantile of.

**3 · Holdings Analysis** — correlation matrix on a fixed −1…+1 diverging
scale; Euler risk decomposition showing each holding's share of portfolio
volatility against its share of capital; OLS beta per holding.

**4 · Efficient Frontier** — a Monte-Carlo cloud shaded by Sharpe, the solved
long-only frontier, the capital market line, and the minimum-volatility,
maximum-Sharpe and current portfolios marked and labelled. The optimal weights
can be applied back to the inputs in one click.

Every chart has a table view behind it, so no value is reachable only through
colour or a tooltip.

| | |
|---|---|
| ![Overview](docs/screenshots/01-overview.png) | ![Risk](docs/screenshots/02-risk.png) |
| Portfolio overview — stat tiles, cumulative return, allocation | Risk — VaR with tail depth, drawdown, rolling volatility |
| ![Holdings](docs/screenshots/03-holdings.png) | ![Frontier](docs/screenshots/04-frontier.png) |
| Holdings — correlation, Euler risk decomposition, beta | Efficient frontier — cloud, solved frontier, capital market line |

---

## For reviewers — where to look

If you have ten minutes and want to see whether this is any good, these are the
parts I would look at:

| What | Where | Why it is worth a look |
|---|---|---|
| A real bug the design caught | [`adjust.py`](quantfolio/data/adjust.py) + [`contracts.py`](quantfolio/data/contracts.py) | Yahoo's "unadjusted" close is already split-adjusted. Re-applying a 1:2 bonus turned a +0.49% day into +101%. The quality gate found it, not me; `adjusted_for` is the fix. |
| A performance fix that came from measuring | [`kernels_np.py`](quantfolio/kernels_np.py) `_fista_quadratic` | The frontier solve took 57s. A closed-form projection and a stopping test on the objective (not the iterate) took it to ~150ms. Both reasons are written down. |
| An assumption made explicit | [`analytics.py`](quantfolio/analytics.py) `RebalanceMode` | `R @ w` silently assumes daily rebalancing — worth 1.5 points of return and ~3,400% annual turnover on the default book. Now a user choice with a cost in bps. |
| Claims checked, not asserted | [`test_estimators.py`](tests/test_estimators.py) | Shrinkage is measured out-of-sample and shipped as an option because it only helps at low T/N — the README states where it does nothing. |
| Two engines, one API | [`engine.py`](quantfolio/engine.py) + [`cpp/`](cpp/) | C++ kernels behind a C ABI bound with ctypes; NumPy fallback with the same signatures; parity pinned by tests. |

Start with [docs/data-flow.md](docs/data-flow.md) — it traces every number from
the network to the screen with clickable line references.

---

## Architecture

```
app.py                    Streamlit page — layout and wiring only
quantfolio/
  ui.py                   cards, metrics, badges, inline SVG icons
  charts.py               Plotly figures + their table twins
  analytics.py            domain calculations, one bundle per render
  data/                   the ingest pipeline
    providers.py          PriceProvider protocol; yfinance is one impl
    store.py              parquet lake: immutable raw, idempotent curated
    contracts.py          data-quality gates
    adjust.py             corporate actions, applied as of a vintage
    calendar.py           NSE session coverage (XBOM proxy)
    symbols.py            symbol normalisation and weights
    service.py            orchestration + the error boundary
    types.py              MarketData, Vintage, QualityReport, DataIssue
  estimators.py           covariance estimators (sample, Ledoit–Wolf)
  engine.py               backend dispatch (ctypes → native, else NumPy)
  kernels_np.py           reference/fallback NumPy kernels
  config.py               design tokens + domain constants
cpp/
  quantcore.h             the C ABI, one declaration block per feature
  stats.cpp               means, covariance, correlation
  timeseries.cpp          rolling vol, equity curve, drawdown, VaR
  factor.cpp              beta/alpha, Euler risk decomposition
  frontier.cpp            Monte-Carlo sampler, optimisers, frontier
  build_info.cpp          version and thread count
  internal/               header-only shared parts: rng, linalg, solver
  build.py                compiler auto-detection and build
tests/
  test_parity.py          cross-method, invariant and native-parity
  test_data.py            symbols, adjustment, gates, store, calendar
  test_estimators.py      shrinkage properties, constrained optimisers
  test_regression.py      pinned golden values
.github/workflows/ci.yml  builds the native core so the parity tests run
```

Nothing below `analytics` imports Streamlit except `data`, which uses it only
for its cache decorator.

**Reading the code?** [docs/data-flow.md](docs/data-flow.md) traces every
feature end to end — where each number enters, which file transforms it into
what, and which file draws it — with clickable line references.

### The data pipeline

Prices are not fetched in the render path.

**Provider** returns *as-traded* bars plus corporate actions, never an adjusted
series. `PriceProvider` is a Protocol; yfinance is one implementation, and
swapping to an NSE feed or an internal market-data service is a new class and
nothing else. Each provider declares what the vendor already applied via
`adjusted_for` -- Yahoo's "unadjusted" close is in fact split-adjusted, and
missing that double-adjusts a 1:2 bonus into a +101% day.

**Store** is a small parquet lake. `raw/` is immutable and append-only -- the
replay log, so a vendor restatement is a diff rather than an invisible rewrite.
`curated/` is upserted idempotently on session date, so re-running a day is a
no-op and restatements are counted. Warm loads are ~15x faster than the network
and need no connection at all.

**Contracts** gate every instrument before it reaches analytics: minimum
history, duplicate and non-monotonic sessions, nulls, non-positive prices,
extreme returns, stale price runs, volume coverage, and session coverage
against the exchange calendar. ERROR drops the instrument; WARN keeps it and
reports it. The extreme-return gate is what caught the double-adjustment bug.

**Adjust** derives the adjusted series with an explicit `as_of` cutoff, so a
historical window reproduces. Verified against the vendor's own adjusted close
at ~2e-07 max daily return deviation across the default universe.

**Vintage** records what produced a number -- source, fetch time, action
cutoff, and whether the last session was still trading -- and is shown in the
header. Every run also writes a manifest to `.data/manifests/` with the
request, the resolved window, every quality check and every issue.

A note on the last bar: a session fetched while it is still trading is
provisional and will move. It is marked as such, never served from cache as
settled, and flagged in the UI. Caching a partial print as final is how a
number silently changes between two page loads.

### Why a C ABI instead of pybind11

`quantcore` exports `extern "C"` functions that speak only in `double*` and
`int`, and Python binds them with `ctypes`. No pybind11, no Python headers, no
build-time coupling to a specific interpreter ABI — build the shared library
once and load it from any 64-bit CPython.

The trade-off is that array shape and dtype are the caller's responsibility;
`engine.py` asserts C-contiguous float64 on every buffer rather than silently
copying, because a silent copy on an output array means a result that never
gets written back.

---

## The quantitative core

### Monte-Carlo sampler

Weights are drawn uniformly from the probability simplex via normalised Exp(1)
variates — a true Dirichlet(1,…,1). Normalising uniform draws instead, which is
the common shortcut, concentrates the cloud near equal weights and understates
how far the frontier actually reaches. `tests/test_parity.py` checks the
per-coordinate variance against `(N−1)/(N²(N+1))`, which is the assertion that
distinguishes the two.

Portfolios are generated in fixed-size blocks, each block seeded from
`(seed, block_index)` rather than from a thread id, then threads claim whole
blocks. The cloud therefore depends on the seed alone — a 4-core laptop and a
64-core box produce identical output.

### Optimisers

Both the minimum-variance and maximum-Sharpe problems are solved with FISTA
(accelerated projected gradient, adaptive restart) over an exact projection.

Maximum Sharpe uses the standard homogenising substitution: minimise `y'Σy`
over `{y ≥ 0, (μ−r)'y = 1}`, then rescale `w = y/Σy`. That turns a non-convex
ratio into a convex QP over a hyperplane-clipped orthant. The projection onto
that set has a closed form — `y_i(λ) = max(0, v_i − λc_i)` is piecewise linear
in the single dual variable λ, so sorting the breakpoints `v_i/c_i` and solving
the linear root on each interval gives the answer in O(N log N) with no
iteration.

If no asset out-earns the risk-free rate, the tangency portfolio does not
exist; both engines fall back to minimum variance and the UI says so rather
than plotting a meaningless point.

### Covariance estimation

The sample covariance estimates N(N+1)/2 parameters, and mean-variance
optimisation reliably loads onto whichever of them is noisiest. Ledoit–Wolf
shrinkage toward a constant-correlation target is available as an option.

Measured, rather than assumed — out-of-sample realised volatility of the
minimum-variance portfolio, estimated on one window and measured on the next:

| T/N | improvement | mean δ |
|---|---|---|
| 1.5 | 1.6% | 0.35 |
| 2.0 | 1.0% | 0.30 |
| 4.0 | 0.5% | 0.22 |
| 12.5 | 0.1% | 0.12 |

So it helps where the theory says it should and does close to nothing
elsewhere. The default universe here is five holdings over three years —
T/N ≈ 148 — where shrinkage is irrelevant, which is why the default estimator
is the plain sample covariance and the UI shows T/N and δ rather than quietly
switching. Section 3 suggests shrinkage only when T/N drops below 4.

### Weight constraints

`max_weight` caps the solved optima. Minimum variance takes the cap through an
exact projection onto {0 ≤ w ≤ cap, Σw = 1}; maximum Sharpe cannot, because the
homogenising substitution turns `w_i ≤ cap` into `y_i ≤ cap·Σy`, which is not a
box constraint and has no closed-form projection — so the capped case optimises
the ratio directly by projected gradient with multiple starts. Both are pinned
against SLSQP in the tests (worst shortfall 3.6e-15 over twelve random
universes).

The Monte-Carlo cloud stays uncapped: it is the unconstrained opportunity set,
and clipping it would quietly redraw the picture the optima are compared to.

### The frontier

Traced as a locus of tangency portfolios over a swept risk-free rate. Every
`r_f` below the highest expected return has a tangency portfolio, and the union
of them *is* the efficient frontier — so one solver draws the whole curve,
already ordered, with no second equality constraint to project onto. Spacing is
geometric in `(μ_max − r_f)`, which puts the samples where the curvature is,
and each solve is warm-started from its predecessor.

### Two performance notes worth recording

Both were measured, not guessed:

- The projection above started life as a bisection on λ. It ran inside every
  FISTA step at a few hundred evaluations per call and made the frontier sweep
  take **57 seconds**. The closed form took it to ~150 ms.
- FISTA then still ran every solve to `max_iter`, having actually converged in
  ~200 iterations. Neither obvious stopping test works here: the *step norm*
  plateaus at a nonzero floor because an adaptive restart leaves `w` unchanged,
  and the *fixed-point residual* plateaus at roughly `step` times the
  gradient's rounding error — around 1e-9 — while the objective is already
  correct to full double precision. Stopping on relative objective improvement
  fixed it.

---

## Conventions

| Quantity | Definition |
|---|---|
| Returns | simple daily; equity curves compound them |
| Annualised volatility | daily σ × √252 |
| Annualised return (tiles) | CAGR over the window |
| Sharpe / Sortino | from daily *excess* returns vs a daily-compounded `r_f`, × √252 |
| Frontier axes | classical mean-variance: μ × 252, Σ × 252 |
| Monthly VaR | overlapping 21-trading-day compounded returns |
| Rebalancing | explicit; defaults to buy & hold, costs charged on turnover |
| Covariance | sample by default; Ledoit–Wolf shrinkage optional |

Sharpe is deliberately not `(CAGR − r_f)/σ`; the two differ by the usual
geometric-versus-arithmetic drag. The frontier uses arithmetic annualisation
because that is what mean-variance is defined in, so the current portfolio sits
correctly against the cloud. Both numbers are right; they answer slightly
different questions.

Monthly VaR uses overlapping windows rather than ~36 non-overlapping calendar
months: far more observations in the tail, which is the part being estimated.
The cost is autocorrelated samples, which matters for a confidence interval and
not for the point estimate.

---

## Tests

```bash
python -m pytest tests -q
```

91 tests. Four kinds of check:

1. **Cross-method** — the optimisers are compared against SciPy's SLSQP, which
   shares no code with them. This is what would catch a bug duplicated across
   both of our own implementations.
2. **Invariants** — risk contributions sum to 1, the frontier is monotone and
   dominates every Monte-Carlo draw, CVaR ≥ VaR, rolling σ matches pandas,
   β of the benchmark against itself is exactly 1.
3. **Native parity** — C++ against NumPy, skipped when the library isn't built.
   VaR is asserted to `rel=1e-14`: the C++ side reimplements
   `numpy.quantile`'s linear interpolation by hand, and this is what keeps the
   two definitions from drifting.

4. **Golden values** — pinned metric values on a fixed synthetic fixture, so a
   refactor that shifts Sharpe from 1.20 to 1.14 fails instead of passing.

The Monte-Carlo clouds are compared in distribution, not point by point — the
two backends use different generators (xoshiro256++ vs PCG64) by design.

The eight native-parity tests skip without a 64-bit C++ toolchain, which is most
development machines. `.github/workflows/ci.yml` builds the core and fails the
job if it did not build, so those tests actually run somewhere rather than
skipping green.

---

## Colour

The chart palette is not a taste call. The series colours in
`quantfolio/config.py` were run through a palette validator against the actual
card surface (`#111113`) and pass the lightness-band, chroma-floor,
CVD-separation, normal-vision and contrast checks — see
[docs/palette-validation.md](docs/palette-validation.md) for the recorded
output and the constraints it implies.

The practical consequence: the frontier markers stop at three hues, and the
"your portfolio" marker uses primary ink rather than a fourth colour, because a
fourth categorical hue fails all-pairs separation against this set. It also
outranks the other two in the reading order, so ink is the right call anyway.

---

## Notes and limits

- Prices come from Yahoo Finance as-traded; corporate actions are applied
  in-house as of a stated vintage. Symbols are normalised to `.NS`;
  `RELIANCE` and `RELIANCE.NS` both work. Yahoo is a scraped, unsupported
  endpoint with no SLA -- fine for development, not a source of record, which
  is why it sits behind `PriceProvider`.
- **Rebalancing is an explicit choice.** `R @ w` -- the obvious way to build a
  portfolio return series -- silently assumes you trade back to target every
  day. On the default book that is worth ~1.5 points of total return against
  buy & hold and implies ~3,400% annual turnover that a costless model never
  charges for. The default is buy & hold.
- Holdings and benchmark are inner-joined onto one calendar before anything is
  computed. NSE holidays differ between an index and its constituents often
  enough to skew a correlation matrix if you let them.
- The optimal weights are **in-sample** optima. They describe the window you
  selected, not the future, and long-only mean-variance on a short window
  routinely produces corner solutions. Treat them as a diagnostic of how far
  the current mix sits from the frontier.
- This is an analytical tool, not investment advice.
