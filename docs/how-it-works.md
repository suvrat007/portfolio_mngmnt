# How it works

A traced walkthrough. For each stage: **which file**, **what shape the data is
in** (with real values from a live run), **what it does to it and why**, and
**where it goes next**.

Companion docs: [`data-flow.md`](data-flow.md) is the call-graph view;
this one is the logic.

All example data below is genuine output from the default portfolio
(RELIANCE, TCS, HDFCBANK, ITC, SUNPHARMA vs Nifty 50, 3 years).

---

# Part 1 · The data pipeline

## Stage 1 — Fetch

**File:** [`quantfolio/data/providers.py`](../quantfolio/data/providers.py)
**In:** a list of symbols and two dates
**Out:** a `PriceFetch` per symbol

```python
yf.download(symbols, auto_adjust=False, actions=True)
```

**`PriceFetch.bars`** — as-traded OHLCV, indexed by session:

```
              open    high     low   close   volume
session_date
2026-08-28  2272.0  2348.5  2263.3  2342.0  4054069
2026-08-31  2342.0  2399.3  2306.2  2399.3  2905846
2026-09-01  2355.0  2372.0  2325.0  2369.0  2678034
```

**`PriceFetch.actions`** — corporate actions, kept *separate*:

```
            dividend  split_ratio
ex_date
2026-01-16      57.0          0.0
2026-05-25      31.0          0.0
2026-07-15      12.0          0.0
```

**`PriceFetch.adjusted_for`** → `{'split'}`

**Why as-traded, not the vendor's adjusted close?** Because a vendor's adjusted
series is silently rewritten every time a dividend is paid. Store the *inputs*
and you can always explain a number; store the *output* and you cannot.

**Why `adjusted_for`?** Yahoo's "unadjusted" close is *already split-adjusted*
— only dividends are left out. Not knowing that double-adjusted a 1:2 bonus and
turned a **+0.49% day into +101%**. Vendor conventions can't be inferred from
the data, so each provider declares its own.

**→ goes to** `store.py` (persisted) and `adjust.py` (transformed).

---

## Stage 2 — Store

**File:** [`quantfolio/data/store.py`](../quantfolio/data/store.py)
**In:** a `PriceFetch`
**Out:** parquet on disk, plus a `StoreStats` record

```
.data/raw/yfinance/TCS.NS/2026-09-03.parquet    immutable, one per fetch date
.data/curated/prices/TCS.NS.parquet             upserted on session_date
.data/curated/actions/TCS.NS.parquet
.data/manifests/<run_id>.json                   lineage
```

**Why two layers?** `raw/` is the replay log — never rewritten, so a vendor
restatement is a *diff* rather than an invisible change. `curated/` is upserted
idempotently keyed on session date, so re-running a day is a no-op and a value
that moved on a date we already had is **counted** as a restatement.

**Reading back** (`store.load`) has three guards, and each exists because of a
specific failure:

| Guard | Prevents |
|---|---|
| Cache starts too late | Serving a short window under a "3Y" label |
| Newest bar was provisional and has since settled | Serving a mid-session partial print as final |
| Calendar expects sessions we lack **and** we haven't asked within 6 h | Serving stale data / hammering the vendor |

That last one is a pair on purpose. The coverage check alone made **every render
refetch**: the exchange calendar expected 2026-09-02 and 09-03, the vendor's
newest bar was 09-01, so the cache never warmed and every page load hit Yahoo.
The cooldown bounds it — *if we asked recently, what they gave us is what they
have*.

**→ goes to** `service.py`, which orchestrates.

---

## Stage 3 — Adjust

**File:** [`quantfolio/data/adjust.py`](../quantfolio/data/adjust.py)
**In:** `bars`, `actions`, an `as_of` date, and `adjusted_for`
**Out:** one adjusted close `Series`

Real output around the 2026-07-15 ex-dividend of ₹12.00:

```
              as_traded    factor  adjusted
2026-07-13       2181.5  0.994547    2169.6     ← before ex-date: scaled
2026-07-14       2200.6  0.994547    2188.6     ← before ex-date: scaled
2026-07-15       2189.2  1.000000    2189.2     ← ex-date onward: untouched
2026-07-16       2201.0  1.000000    2201.0
```

Check the factor by hand: previous close 2200.6, dividend 12.00 →
`(2200.6 − 12) / 2200.6` = **0.994547**. That's the number in the table.

**The rule:** an action scales every price **strictly before** its ex-date. The
most recent price is never touched — it's what actually traded. Factors
compound, so three actions multiply together.

**`as_of` is the point-in-time switch.** Only actions with `ex_date <= as_of`
are applied, so re-running a historical report reproduces the historical answer.

**Note this does not change returns for a fixed window** — back-adjustment for a
later action rescales the whole window by one constant, so returns are
invariant. What it protects is the price *level*, vendor restatements, and
auditability. (I originally claimed it changed Sharpe; I measured it across four
vintages and it does not. The doc says what the measurement said.)

**→ goes to** `contracts.py` for validation.

---

## Stage 4 — Validate

**File:** [`quantfolio/data/contracts.py`](../quantfolio/data/contracts.py)
**In:** a `PriceFetch` and its adjusted series
**Out:** a `QualityReport` — 9 checks, each `pass` / `warn` / `error`

| Check | Catches |
|---|---|
| `min_observations` | too little history to say anything |
| `no_duplicate_sessions`, `sessions_monotonic` | a malformed vendor response |
| `no_null_close`, `positive_prices` | partial data |
| `no_extreme_returns` (>20%) | **an unapplied corporate action** |
| `no_stale_prices` | vendor replaying its last known price |
| `has_volume` | a dead or mis-keyed instrument |
| `session_coverage` | a vendor outage (vs the exchange calendar) |

ERROR drops the instrument; WARN keeps it and reports it.

**`no_extreme_returns` is the one that earned its keep** — it fired on exactly
the two symbols that had splits, which is how the double-adjustment bug was
found. I didn't spot it by reading code.

**→ goes to** `service.py`, which drops failures and assembles.

---

## Stage 5 — Align and difference

**File:** [`quantfolio/data/service.py`](../quantfolio/data/service.py)
**Out:** a `MarketData` bundle

```python
panel   = pd.DataFrame({sym: adjusted[sym] for sym in usable + [benchmark]})
panel   = panel.loc[start:end].dropna(how="any")     # inner join
returns = panel[usable].pct_change().dropna()
```

**Why the inner join first?** NSE holidays differ between an index and its
constituents often enough to skew a correlation matrix if you let them. One
calendar, then everything.

Real output:

```
MarketData.returns    shape (736, 5)

              RELIANCE.NS   TCS.NS  HDFCBANK.NS   ITC.NS  SUNPHARMA.NS
2026-08-31       -0.00406  0.06711     -0.00281 -0.05019       0.03737
2026-09-01        0.02506 -0.01263      0.00409  0.04344      -0.02811
```

And the kernel-ready form:

```
returns_matrix() → R  (736, 5) float64, C-contiguous
benchmark_vector() → b  (736,)
```

**`R` and `b` are the entire input to everything that follows.** Every number on
the dashboard is a function of those two arrays.

---

# Part 2 · The statistics

All of these take `R` (or a column of it) and `b`.

## Beta — where it comes from

**File:** [`quantfolio/kernels_np.py`](../quantfolio/kernels_np.py) → `beta()`
· C++ twin in [`cpp/factor.cpp`](../cpp/factor.cpp)

It's an OLS regression slope, computed directly — no regression library:

```
beta_i  = cov(r_i, b) / var(b)
alpha_i = mean(r_i) − beta_i × mean(b)
R²_i    = cov(r_i, b)² / (var(r_i) × var(b))
```

```python
dR     = R - R.mean(axis=0)          # centre every column
cov_jb = dR.T @ db                   # (N,) covariance with the benchmark
var_j  = einsum("tj,tj->j", dR, dR)  # (N,) each asset's own variance
beta_  = cov_jb / var_b
```

All `N` assets in one pass. `beta = 1` moves with the index; above 1 amplifies.

**Called from two places, and the second is the trick:**

| Caller | Passes | Gets |
|---|---|---|
| [`analytics/holdings.py`](../quantfolio/analytics/holdings.py) | `R` (T×N) | beta per holding |
| [`analytics/performance.py`](../quantfolio/analytics/performance.py) | `port.reshape(-1, 1)` (T×1) | the **portfolio's** beta |

Same kernel — the portfolio is just a one-column matrix.

**→ displayed by** `charts.beta_bars` (bars, one colour, reference line at β=1).

## The rest, in one table

| Statistic | Formula | File |
|---|---|---|
| Volatility | `std(r, ddof=1) × √252` | `analytics/performance.py` |
| CAGR | `equity[-1]^(1/years) − 1` | `analytics/helpers.py` |
| Sharpe | `mean(excess)/std(excess) × √252`, `excess = r − rf_daily` | `analytics/performance.py` |
| Sortino | `mean(excess)×252 / (downside_dev × √252)` | `analytics/performance.py` |
| Drawdown | `equity / cummax(equity) − 1` | `cpp/timeseries.cpp` |
| VaR | `−quantile(r, 1−conf)` | `cpp/timeseries.cpp` |
| CVaR | `−mean(r[r <= q])` | `cpp/timeseries.cpp` |
| Risk share | `Σw/σ` then `w × that / σ` | `cpp/factor.cpp` |

Three details worth knowing:

- **`rf_daily = (1+rf)^(1/252) − 1`** — compounded, not divided by 252.
- **Sharpe is not `(CAGR − rf)/σ`.** It's built from daily excess returns; the
  two differ by the geometric-vs-arithmetic drag. Ours is the self-consistent one.
- **Monthly VaR uses *overlapping* 21-day windows**, in log space so it's O(T):
  `expm1(log_cum[21:] − log_cum[:-21])`. ~700 observations instead of ~36. The
  cost is autocorrelated samples — matters for a confidence interval, not the
  point estimate. At 99% the tail is ~8 observations, and the tile says so.

---

# Part 3 · Portfolio construction

**File:** [`quantfolio/analytics/rebalancing.py`](../quantfolio/analytics/rebalancing.py)
**In:** `R` (T×N), weights `w` (N,), a policy, a cost in bps
**Out:** `(daily_returns (T,), annual_turnover)`

The obvious way is `port = R @ w` — but that **silently assumes you rebalance
every day**, because otherwise the weights drift with prices.

Measured on the default book:

| Policy | Total return | Turnover/yr |
|---|---|---|
| Buy & hold | **3.2%** | 0% |
| Quarterly | 2.7% | 28% |
| Monthly | 2.1% | 45% |
| Daily (`R @ w`) | **1.7%** | **~3,400%** |

1.5 points from an assumption nobody chose. The loop tracks actual value:

```python
value = w.copy()
for t in range(T):
    value *= (1 + R[t])                # holdings drift
    ret = value.sum() / start - 1
    if rebalance_today:
        turnover = abs(w * total - value).sum() / total
        ret -= turnover * cost_bps / 1e4
        value = w * total              # trade back
```

A regression test pins `DAILY` at zero cost to reproduce `R @ w` exactly.

**→ the resulting `port` series feeds** performance, risk and rolling volatility.

---

# Part 4 · Covariance

**File:** [`quantfolio/estimators.py`](../quantfolio/estimators.py)
**In:** `R`
**Out:** `Σ` (N×N) and a shrinkage intensity `δ`

```
Σ = (1/(T−1)) · Rᶜᵀ Rᶜ           portfolio variance = wᵀΣw
```

**The problem:** `N(N+1)/2` parameters. 20 holdings → 210 numbers. Mean-variance
optimisation loads onto whichever is noisiest — which is why unregularised
max-Sharpe returns 100% of one stock.

**Ledoit–Wolf shrinkage:** `Σ_shrunk = δ·F + (1−δ)·S`, where `F` keeps each
asset's own variance but replaces every correlation with the average one. `δ` is
derived from the data.

Measured out-of-sample (estimate on one window, measure realised vol on the next):

| T/N | 1.5 | 2.0 | 4.0 | 12.5 |
|---|---|---|---|---|
| improvement | 1.6% | 1.0% | 0.5% | **0.1%** |

Helps exactly where theory says and nowhere else. **Off by default**, with T/N
and δ shown in the UI. "I measured it and it does nothing in my default case" is
a stronger answer than "I added shrinkage."

**→ goes to** `analytics/holdings.py` and `analytics/frontier.py`.

---

# Part 5 · Monte Carlo

**Files:** [`kernels_np.py`](../quantfolio/kernels_np.py) `random_portfolios()`
· [`cpp/frontier.cpp`](../cpp/frontier.cpp) `sample_block()`
**In:** `mu` (N,), `Σ` (N×N), a count, a seed, `rf`
**Out:** three arrays of length `n` — return, volatility, Sharpe

## Generating one random portfolio

A portfolio is a point on the **probability simplex**: `w ≥ 0`, `Σw = 1`.

**The wrong way** (common): draw N uniforms, normalise. Their sum concentrates
by the CLT, so the cloud bunches near equal weights and understates how far the
frontier reaches.

**The right way** — normalised Exp(1), which *is* Dirichlet(1,…,1), which *is*
uniform on the simplex:

```python
e = rng.exponential(size=(n_port, n_assets))
w = e / e.sum(axis=1, keepdims=True)
```

**How I know it's right:** Dirichlet(1,…,1) has per-coordinate variance
`(N−1)/(N²(N+1))`. Normalised uniforms pass a *mean* check and fail that
*variance* check — so the test asserts on variance.

## Scoring all 5,000 at once

```python
ret = w @ mu
var = einsum("ij,jk,ik->i", w, cov, w)     # batched wᵀΣw
sharpe = (ret - rf) / sqrt(var)
```

## The C++ version and its seeding

Generates in **blocks of 512**, each block seeding its own xoshiro256++ stream
from `(seed, block_index)` — **not** a thread id. Threads claim whole blocks.

**Why it matters:** the cloud depends on the *seed alone*. A 4-core laptop and a
64-core server produce byte-identical output. Seeded per thread, the picture
would change with the machine — and a user comparing a screenshot later would be
misled. A test asserts two runs with one seed are `array_equal`.

**→ goes to** `charts.efficient_frontier` as the shaded cloud.

---

# Part 6 · The optimisers

**File:** [`quantfolio/kernels_np.py`](../quantfolio/kernels_np.py) ·
C++ twin [`cpp/frontier.cpp`](../cpp/frontier.cpp) ·
shared solver [`cpp/internal/solver.hpp`](../cpp/internal/solver.hpp)

## Minimum variance

```
minimise wᵀΣw   s.t.  w ≥ 0, Σw = 1
```

Convex. **FISTA** — accelerated projected gradient: step downhill
(`∇f = 2Σw`), project back onto the simplex, add momentum, restart the momentum
if the objective rises. The projection is exact (Duchi 2008): sort, threshold,
`w = max(v − θ, 0)`.

## Maximum Sharpe

```
maximise (wᵀmu − rf) / √(wᵀΣw)
```

A **ratio** — not convex. The standard substitution fixes it:

```
minimise yᵀΣy   s.t.  y ≥ 0, (mu − rf)ᵀy = 1      then  w = y / Σy
```

Now convex. Its feasible set is a hyperplane clipped to the non-negative
orthant, and the projection has a **closed form**: `y_i(λ) = max(0, v_i − λc_i)`
is piecewise linear in one dual variable, so sorting the breakpoints `v_i/c_i`
gives λ in O(N log N).

**Edge case:** if no asset out-earns `rf`, no tangency portfolio exists. Falls
back to minimum variance, returns a status code, and the UI omits the marker.

## The frontier curve

Rather than a return-targeted QP per point (two equality constraints,
needing alternating projections), it **sweeps `rf`**:

> Every `rf` below the highest expected return has a tangency portfolio, and the
> union of those tangency points **is** the efficient frontier.

One solver, already ordered. Geometric spacing in `(mu_max − rf)` puts samples
where the curvature is; each solve warm-starts from its predecessor.

## Weight caps

Capping keeps min-variance convex (capped-simplex projection by bisection) but
**breaks the max-Sharpe substitution** — `w_i ≤ cap` becomes `y_i ≤ cap·Σy`,
not a box constraint. So the capped case ascends the Sharpe ratio directly with
multi-start, pinned against SciPy SLSQP: **worst shortfall 3.6e-15** over 12
random universes.

---

# Part 7 · The dual engine

**File:** [`quantfolio/engine.py`](../quantfolio/engine.py)

Every kernel exists twice — C++ and NumPy — with identical signatures.
`engine.py` picks one at import and **rebinds the module-level names**, so
`analytics` never branches on which is live.

Bound with **ctypes over a plain C ABI**: no pybind11, no Python headers. Build
once, load from any 64-bit CPython.

Four things worth being able to say:

- **Python allocates every output buffer.** C++ never allocates for Python.
- **`_buf()` asserts** float64 + C-contiguous rather than coercing — a silent
  copy of an *output* array would be written to and discarded.
- Return values are `int` status codes, translated into Python exceptions.
- **`-ffast-math` was removed.** It implies `-ffinite-math-only`, letting the
  compiler assume NaN never occurs — but `rolling_std` writes NaN deliberately
  and four sites branch on `isfinite`. GCC also links `crtfastmath.o`, which
  sets FTZ/DAZ **process-wide** and would change NumPy's denormal handling in
  the same interpreter.

---

# Part 8 · Making it fast, and knowing it

## The symptom

The frontier solve took **57 seconds**.

## Fix 1 — the projection was a bisection

It found λ by bracket-and-halve: a few hundred O(N) evaluations **per call** —
inside every FISTA iteration, thousands of iterations, 60 frontier points.
Replaced with the closed form above; the inner loop disappeared.

## Fix 2 — the solver never stopped

Instrumenting the loop showed it converged to full double precision at
**~200 iterations**, then spun for another 4,800. Neither obvious test worked:

| Test | Why it failed |
|---|---|
| Step norm `‖w_new − w‖` | An adaptive restart leaves `w` unchanged, so it plateaus at a nonzero floor |
| Fixed-point residual | Plateaus at ~`step` × gradient rounding error — measured **5.6e-10**, far above any useful tolerance |

The objective was already correct to 16 digits, so the test became **relative
objective improvement**: stop when the answer stops changing.

## Measured, just now

| Operation | Time |
|---|---|
| `random_portfolios` 5,000 | 1.0 ms |
| `random_portfolios` 100,000 | 20.6 ms |
| `min_variance` | 1.0 ms *(was ~100 ms)* |
| `max_sharpe` | 0.5 ms |
| **`efficient_frontier` (60 pts)** | **101 ms** *(was 57,000 ms)* |

**How I knew it was faster:** the same benchmark before and after — *and* the
objective values compared to 15 decimals to confirm the answer didn't change. A
speedup that alters the result isn't a speedup.

## The other wins

| Change | Effect |
|---|---|
| Warm starts along the sweep | consecutive solves start from their neighbour |
| One Lipschitz estimate shared | one power iteration instead of an SVD per solve |
| `st.cache_data` on `compute()` | 2,536 ms → 212 ms on a repeat |
| Parquet cache | warm load ~15× faster, and needs no network |

---

# Part 9 · Knowing it's correct

| Kind | Catches | File |
|---|---|---|
| **Cross-method** | a bug duplicated across *both* my implementations (vs SciPy SLSQP) | `test_estimators.py`, `test_parity.py` |
| **Invariants** | risk shares sum to 1; frontier monotone and dominates every draw; CVaR ≥ VaR; β of the benchmark against itself is exactly 1 | `test_parity.py` |
| **Native parity** | C++ vs NumPy; VaR to `rel=1e-14` | `test_parity.py` |
| **Golden values** | a refactor moving Sharpe 1.20 → 1.14 | `test_regression.py` |

Two worth quoting:

- **"The optimiser must beat the sampler."** If 40,000 random draws ever find a
  higher Sharpe than the solved optimum, the optimiser is wrong.
- **Cross-source reconciliation.** The derived adjusted series vs the vendor's
  own: **~2e-07** max deviation on daily returns. That's what confirmed the
  double-adjustment fix.

Monte-Carlo clouds are compared **in distribution**, not point by point — the
backends use different generators by design.

---

# Self-check

**Basic**
1. Why store as-traded prices instead of adjusted ones?
2. What is `R`, what shape, and what produces it?
3. Where does beta come from — which formula, which file, who calls it twice?

**Intermediate**
4. Why is Sharpe built from daily excess returns rather than `(CAGR − rf)/σ`?
5. What does `R @ w` silently assume, and what is that worth in points?
6. Why overlapping windows for monthly VaR, and what's the cost?
7. Why normalised Exp(1) rather than normalised uniforms — and which test would
   catch the difference?

**Advanced**
8. Why isn't max-Sharpe directly solvable, and what substitution fixes it?
9. Why does sweeping `rf` trace the whole efficient frontier?
10. Why did *both* obvious stopping tests fail, and what replaced them?
11. Why was `-ffast-math` removed?
12. Why is the Monte-Carlo seeded per block rather than per thread?

**About the work**
13. Name a bug you found and what found it. *(Extreme-return gate → double-adjustment.)*
14. Name a claim you tested and disproved. *(Shrinkage; also that vintages move Sharpe.)*
15. Name a fix that created a new bug. *(Cache coverage check → cache never warmed.)*
