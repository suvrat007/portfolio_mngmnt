# Data flow — how a number gets from Yahoo Finance to the screen

A code-reading companion. Every feature is traced as a chain: **where the data
enters → which file transforms it into what → which file draws it.** File
references are clickable and carry line numbers.

Read §1–§3 once to get the shape of the system, then jump to whichever feature
in §5 you're looking at.

---

## 1. The whole thing in one line

```
Yahoo Finance ─┐
               ├→ providers → store → contracts → adjust → service
local parquet ─┘   (as-traded  (raw +   (DQ gates)  (point-  (orchestrate,
                    + actions)  curated)             in-time) error boundary)
                                                        │
                                                        ▼
                                                   MarketData
                                                        │
              analytics.py → charts.py → app.py → browser
               (Analytics)     (Chart)   (Streamlit)
                    ↕
              engine.py → C++ .dll  (or NumPy)
```

One rule explains most of the structure: **data flows one way and never turns
back.** `charts.py` never fetches. `analytics.py` never draws. `app.py` never
calculates. Each layer only knows about the one below it.

---

## 2. The layer map

| Layer | File | Job | Takes | Returns |
|---|---|---|---|---|
| Page | [app.py](app.py) | layout + wiring only | user widget input | nothing (writes to screen) |
| Markup | [ui.py](quantfolio/ui.py) | cards, metrics, icons | strings | HTML strings |
| Figures | [charts.py](quantfolio/charts.py) | Plotly figures | `Analytics` | `Chart` |
| Maths | [analytics.py](quantfolio/analytics.py) | all domain calculation | `MarketData` + weights | `Analytics` |
| Data | [data/](quantfolio/data/) | fetch, store, gate, adjust | tickers + dates | `MarketData` |
| Dispatch | [engine.py](quantfolio/engine.py) | pick a backend | arrays | arrays |
| Kernels | [kernels_np.py](quantfolio/kernels_np.py) / [cpp/](cpp/) | the actual arithmetic | `float64` arrays | `float64` arrays |
| Constants | [config.py](quantfolio/config.py) | tokens + defaults | — | — |

**Import direction:** `app → ui → charts → analytics → data/engine → kernels`.
Nothing ever imports upward. Only `data/service.py` imports Streamlit below the page
layer, and only for its cache decorator.

---

## 3. The three data structures that carry everything

Almost every function signature in the app mentions one of these three. Learn
them and the rest reads easily.

### `MarketData` — [data/types.py](quantfolio/data/types.py)

What comes out of the pipeline, cleaned. Produced once per render.

```python
market.prices              # DataFrame (T x N)  point-in-time adjusted close
market.prices_traded       # DataFrame (T x N)  as-traded close, for audit
market.returns             # DataFrame (T-1 x N) simple daily returns
market.benchmark_prices    # Series   (T,)
market.benchmark_returns   # Series   (T-1,)
market.vintage             # Vintage — as_of, fetched_at, sources, provisional
market.issues              # list[DataIssue] — severity-tagged
market.quality             # dict[symbol, QualityReport] — every gate, every check
market.returns_matrix()    # ndarray (T-1, N) float64, C-contiguous  ← for kernels
market.benchmark_vector()  # ndarray (T-1,)   float64, C-contiguous  ← for kernels
```

`T` = trading days, `N` = holdings. The `_matrix()`/`_vector()` methods exist
because the kernels need raw contiguous float64, not pandas objects.

### `Analytics` — [analytics.py:93](quantfolio/analytics.py#L93)

Every number the dashboard displays, computed once and passed to every chart.

```python
a.performance   # PerformanceStats — returns, Sharpe, drawdown  (analytics.py:31)
a.risk          # RiskStats        — VaR, rolling vol, drawdown series (:53)
a.holdings      # HoldingStats     — per-holding frame + correlation (:69)
a.frontier      # FrontierResult   — cloud, curve, 3 optimal points (:76)
a.labels        # list[str]        — display symbols, e.g. "RELIANCE"
a.weights       # ndarray (N,)     — normalised, sums to 1
a.compute_ms    # float            — shown in the header pill
```

### `Chart` — [charts.py:28](quantfolio/charts.py#L28)

What a chart builder returns. Three fields, always.

```python
chart.fig       # go.Figure       — the Plotly figure
chart.table     # pd.DataFrame    — the same values as a table
chart.caption   # str             — the one-line "so what"
```

Every builder returns all three. The table is not optional — it's how a value
stays readable without colour or hover.

---

## 4. The main render trace

This is what happens top-to-bottom on every interaction. Streamlit re-runs
`app.py` from line 1 each time any widget changes.

**Step 1 — collect input.** [`sidebar()`](app.py#L71) draws every widget and
returns a plain dict:

```python
{"symbols": ["RELIANCE.NS", ...],   # from parse_tickers()
 "weights_pct": {"RELIANCE.NS": 20.0, ...},
 "start": date, "end": date, "benchmark": "Nifty 50",
 "risk_free": 0.065, "var_conf": 0.95, "rolling_window": 30,
 "n_portfolios": 5000, "seed": 20260808}
```

Ticker text → symbols happens in
[`parse_tickers()`](quantfolio/data/symbols.py#L47), which splits on commas/spaces and
calls [`normalise_ticker()`](quantfolio/data/symbols.py#L29) to append `.NS`.

**Step 2 — fetch.** [app.py:443](app.py#L443) calls `load_market_data(...)`
→ returns `MarketData` (or `None`). See §5.0 for the inside of this.

**Step 3 — normalise weights.** [app.py:457](app.py#L457):

```python
kept = {s: weights_pct[s] / 100.0 for s in market.symbols}   # percent → fraction
weights, rescaled = normalise_weights(kept)                  # symbols.py:57, scale to sum 1
w = np.array([weights[s] for s in market.symbols])           # ndarray (N,), order matters
```

The re-keying on `market.symbols` is deliberate: if a ticker was dropped in
step 2, its weight is dropped with it and the rest are rescaled.

**Step 4 — calculate.** [app.py:461](app.py#L461) calls
[`compute()`](quantfolio/analytics.py#L297) → returns one `Analytics`.

**Step 5 — draw.** [app.py:491-494](app.py#L491):

```python
section_overview(a, benchmark)   # app.py:234
section_risk(a)                  # app.py:298
section_holdings(a, benchmark)   # app.py:337
section_frontier(a)              # app.py:358
```

Each section calls chart builders and hands the results to
[`_chart_card()`](app.py#L218), which renders the card shell:

```python
ui.card_head(title, icon, sub)                 # heading HTML
st.plotly_chart(chart.fig, ...)                # the figure
st.markdown(chart.caption)                     # the "so what" line
with st.expander("Table view"): st.dataframe(chart.table)
```

### Inside `compute()` — [analytics.py:297](quantfolio/analytics.py#L297)

The order matters, because later steps reuse earlier results:

| Line | Call | Produces |
|---|---|---|
| [322](quantfolio/analytics.py#L322) | `_portfolio_path(R, w, index, rebalance, cost_bps)` | `port` — ndarray (T,), plus annualised turnover |
| [324](quantfolio/analytics.py#L324) | `_performance(port, bench, index, rf)` | `PerformanceStats` + `port_eq`, `bench_eq` equity curves |
| [325](quantfolio/analytics.py#L325) | `_risk(port, bench, port_eq, ...)` | `RiskStats` — reuses `port_eq` rather than recomputing |
| [327](quantfolio/analytics.py#L327) | `engine.covariance(R) * 252` | `ann_cov` — ndarray (N, N), annualised |
| [328](quantfolio/analytics.py#L328) | `R.mean(axis=0) * 252` | `mu` — ndarray (N,), annualised arithmetic mean |
| [330](quantfolio/analytics.py#L330) | `_holdings(R, bench, w, labels, ann_cov)` | `HoldingStats` |
| [331](quantfolio/analytics.py#L331) | `_frontier(mu, ann_cov, w, rf, ...)` | `FrontierResult` |
| [333](quantfolio/analytics.py#L333) | `return Analytics(...)` | the bundle |

`mu` and `ann_cov` are computed once at lines 327–328 and passed into both
`_holdings` and `_frontier` — the covariance is never computed twice.

---

## 5. Feature-by-feature traces

### 5.0 The ingest pipeline (the entry point for everything)

**Enters as:** parquet from the local lake, or JSON over HTTPS on a miss.

```
app.py  load_market_data(symbols, "Nifty 50", start, end, as_of=None)
   │                                                       └ action cutoff, defaults to `end`
   ├─ service.py  _gather()
   │    ├─ store.load(sym, start, end)  for each symbol      ← parquet, no network
   │    │     · None if the cache starts too late to cover the window
   │    │     · None if the newest cached bar was provisional and has since
   │    │       settled -> forces a refetch of a stale partial print
   │    ├─ provider.fetch(missing, start, end)               ← only the misses
   │    │     · yfinance auto_adjust=False, actions=True
   │    │     · as-traded OHLCV + dividends/splits, kept apart
   │    │     · declares adjusted_for={"split"} -- Yahoo pre-applies splits
   │    │     · ProviderError is CAUGHT: becomes a DataIssue, not a traceback
   │    └─ store.write(fetch)
   │          · raw/<source>/<symbol>/<ingest_date>.parquet   immutable
   │          · curated/prices/<symbol>.parquet               idempotent upsert
   │          · counts restatements: a value that moved on a date we already had
   │
   ├─ adjust.adjusted_close(bars, actions, as_of, adjusted_for)
   │       back-adjustment: an action scales every price strictly before its
   │       ex-date. Only actions with ex_date <= as_of apply, so a historical
   │       window reproduces.
   │
   ├─ contracts.validate(fetch, adjusted) -> QualityReport
   │       ERROR -> drop the instrument     WARN -> keep it, report it
   │       min history · duplicate/non-monotonic sessions · nulls · non-positive
   │       prices · extreme returns · stale runs · volume · session coverage
   │
   ├─ align:  panel.dropna(how="any")  ← inner join across holdings AND benchmark
   │          panel_truncation() reports any symbol whose short history just
   │          truncated every other holding
   │
   ├─ Vintage: as_of, fetched_at, sources, from_cache, provisional
   │
   └─ store.write_manifest(run_id, {...})   ← lineage: request, resolved window,
                                              every check, every issue
```

**Returns:** `MarketData`, or `None` if nothing usable survived.

**Displayed by:** [app.py:447](app.py#L447) renders an empty state on `None`;
[app.py:481](app.py#L481) renders `market.issues` as a warning callout listing
each dropped ticker and why.

---

### 5.1 Metric cards — total return, CAGR, volatility, Sharpe, Sortino, max drawdown

**On screen:** the six tiles across the top of Section 1.

```
analytics.py:324  _performance(port, bench, index, risk_free)
   │
   ├─ engine.equity_curve(port, 1.0)        → port_eq  ndarray (T,)  compounding curve
   ├─ np.std(port, ddof=1) * sqrt(252)      → ann_volatility
   ├─ rf_d = (1+rf)^(1/252) - 1             → daily risk-free (compounded, not divided)
   ├─ excess = port - rf_d
   │    sharpe  = mean(excess)/std(excess) * sqrt(252)
   ├─ engine.downside_deviation(port, rf_d) → dsd; sortino = mean(excess)*252 / (dsd*sqrt(252))
   ├─ engine.max_drawdown(port_eq)          → MaxDrawdown(depth, peak_idx, trough_idx, recovery_idx)
   │    indices are positions in `index`, converted to Timestamps here
   ├─ _cagr(port_eq, years)                 → cagr; calmar = cagr / |max_dd|
   └─ engine.beta(port.reshape(-1,1), bench) → portfolio beta, tracking error, info ratio
```

**Returns:** `PerformanceStats` ([analytics.py:31](quantfolio/analytics.py#L31)).

**Displayed by:** [`section_overview()`](app.py#L234) → [`ui.metric()`](quantfolio/ui.py#L154),
which emits a `.qf-metric` div (label + icon, big value, delta line). Values are
formatted by [`ui.fmt_pct`/`fmt_ratio`](quantfolio/ui.py#L60). No chart involved —
these are stat tiles, straight HTML.

---

### 5.2 Cumulative return vs benchmark (line chart)

```
_performance()  → a.portfolio_equity, a.benchmark_equity   (Series, growth of 1)
   │
charts.py:106  cumulative_return(a, benchmark_label)
   ├─ port  = (a.portfolio_equity - 1) * 100     ← rebase to 0%, so both series
   ├─ bench = (a.benchmark_equity - 1) * 100        share one axis honestly
   ├─ two Scatter traces: benchmark orange (PALETTE.series_2), portfolio blue (series_1)
   ├─ _endpoint_label() on each final point       ← charts.py:87
   └─ table = DataFrame(Date, Portfolio %, Benchmark %)
```

**Displayed by:** [app.py:277](app.py#L277) via `_chart_card(...)`.

---

### 5.3 VaR / CVaR, rolling volatility, drawdown series

All three come out of one call: [`_risk()`](quantfolio/analytics.py#L192).

```
analytics.py:325  _risk(port, bench, port_eq, index, confidence, window)
   │
   ├─ engine.hist_var(port, 0.95)            → VarResult(var, cvar)   daily
   │     kernel sorts returns, takes the (1-conf) quantile, negates it
   │
   ├─ _overlapping_period_returns(port, 21)  → ndarray, 21-day compounded returns
   │     analytics.py:124 — done in log space (cumsum of log1p, windowed diff): O(T)
   │     └─ engine.hist_var(monthly, 0.95)   → monthly VaR / CVaR
   │
   ├─ engine.rolling_std(port, window, 1) * sqrt(252)  → rolling_vol      Series
   │     same for bench                                → rolling_vol_benchmark
   │
   └─ engine.drawdown(port_eq)               → drawdown  Series, values in (-1, 0]
```

**Returns:** `RiskStats` ([analytics.py:53](quantfolio/analytics.py#L53)).

**Displayed by** [`section_risk()`](app.py#L298) as four metric tiles plus three charts:

| Chart | Builder | Reads |
|---|---|---|
| Drawdown over time | [charts.py:148](quantfolio/charts.py#L148) | `a.risk.drawdown` + `a.performance.max_dd_*` for the annotation |
| Rolling volatility | [charts.py:186](quantfolio/charts.py#L186) | `a.risk.rolling_vol`, `rolling_vol_benchmark`, `rolling_vol_mean` |
| Return distribution | [charts.py:224](quantfolio/charts.py#L224) | `a.portfolio_returns` as a histogram, with `var_daily`/`cvar_daily` as vlines |

---

### 5.4 Correlation matrix, risk contribution, beta

All three come out of [`_holdings()`](quantfolio/analytics.py#L225).

```
analytics.py:330  _holdings(R, bench, weights, labels, ann_cov)
   │
   ├─ engine.correlation(R)                  → ndarray (N, N)
   │     → wrapped as DataFrame(index=labels, columns=labels)
   │
   ├─ engine.beta(R, bench)                  → BetaResult(beta, alpha, r2), each (N,)
   │
   ├─ engine.risk_contribution(weights, ann_cov)  → RiskContribution
   │     sigma = sqrt(w'Σw);  mctr = Σw/sigma;  cctr = w*mctr;  pct = cctr/sigma
   │     pct sums to exactly 1 — that's the Euler property, and a test asserts it
   │
   └─ builds one DataFrame, one row per holding:
      Holding | Weight | Risk share | Beta | Alpha | R2 | Ann. return
              | Ann. volatility | MCTR | CCTR | Risk / weight
```

**Returns:** `HoldingStats` ([analytics.py:69](quantfolio/analytics.py#L69)) —
the frame, the correlation DataFrame, and `portfolio_sigma`.

**Displayed by** [`section_holdings()`](app.py#L337):

| Chart | Builder | Reads from the frame |
|---|---|---|
| Correlation heatmap | [charts.py:267](quantfolio/charts.py#L267) | `a.holdings.correlation`; diagonal masked to NaN, fixed −1…+1 diverging scale |
| Risk vs capital weight | [charts.py:311](quantfolio/charts.py#L311) | `Weight` and `Risk share` columns, grouped bars |
| Beta bars | [charts.py:347](quantfolio/charts.py#L347) | `Beta` column, `R2` in the tooltip |

---

### 5.5 Efficient frontier (the centrepiece)

**Enters as:** `mu` (N,) and `ann_cov` (N, N) from
[analytics.py:327-328](quantfolio/analytics.py#L327).

```
analytics.py:331  _frontier(mu, ann_cov, weights, rf, n_portfolios, seed, curve_points)
   │
   ├─ engine.random_portfolios(mu, cov, 5000, seed, rf)
   │     → (ret, vol, sharpe, None)   three ndarrays of length 5000
   │     weights drawn as normalised Exp(1) = uniform on the simplex
   │
   ├─ engine.max_sharpe(mu, cov, rf)   → w  (N,)   tangency portfolio
   ├─ engine.min_variance(cov)         → w  (N,)   minimum-variance portfolio
   │
   ├─ point(w) = (vol, ret, sharpe)    ← applied to max-Sharpe, min-vol AND the
   │                                      user's own weights, so all three sit in
   │                                      the same units as the cloud
   │
   └─ engine.efficient_frontier(mu, cov, 60)  → Frontier(ret, vol, weights)
         swept risk-free rate; ~25 points survive the dominance filter
```

**Returns:** `FrontierResult` ([analytics.py:76](quantfolio/analytics.py#L76)).

**Drawn by** [`efficient_frontier()`](quantfolio/charts.py#L417), which layers
six traces in this order (order = z-order):

1. `Scattergl` cloud, 5000 points, coloured by Sharpe on the sequential blue ramp
2. the solved frontier curve, white 2px line
3. the capital market line, thin ray from `(0, rf)` through the tangency point
4. min-volatility marker — aqua diamond
5. max-Sharpe marker — orange star
6. your portfolio — white circle, drawn last so it sits on top

then three arrow annotations, offset apart because min-vol and your portfolio
routinely overlap.

**Displayed by** [`section_frontier()`](app.py#L358), which also renders three
summary tiles and the "Optimal weights" expander. That expander holds the only
**write-back** path in the app:

```
app.py:414  st.button(..., on_click=_apply_weights, args=(f.max_sharpe_weights,))
   └─ app.py:55  _apply_weights(w)
        └─ st.session_state["w__RELIANCE.NS"] = round(w[i] * 100, 4)
             → Streamlit reruns → sidebar() reads the new values → whole trace repeats
```

---

## 6. The engine layer — where the arithmetic actually happens

`analytics.py` only ever calls `engine.<something>`. It never knows whether the
answer came from C++ or NumPy.

### How the backend gets chosen

```
engine.py:398   use_backend(os.environ.get("QUANTFOLIO_ENGINE", "auto"))   ← runs at import
   │
   ├─ "auto"   → _try_native() or the NumPy backend
   ├─ "native" → _try_native(), raise if missing
   └─ "numpy"  → force NumPy
        │
   engine.py:318  _try_native()
        ├─ look for quantfolio/_native/quantcore.dll (.so / .dylib)
        ├─ ctypes.CDLL(path)
        ├─ NativeKernels._bind()        ← declare argtypes/restype for all 18 functions
        └─ NativeKernels._smoke_test()  ← call qc_mean, compare against NumPy
                                          a bad build fails here, not mid-render
   │
   engine.py:391  _rebind()
        └─ writes the active backend's methods onto the module globals, so
           `engine.covariance` IS the chosen implementation — no per-call dispatch
```

The sidebar radio at [app.py:189](app.py#L189) calls `use_backend()` again to
switch live, and [`describe()`](quantfolio/engine.py#L369) feeds the header pill.

### What crosses the boundary (native path)

```
analytics.py    engine.covariance(R)
   │
engine.py:153   NativeKernels.covariance(R)
   ├─ R = _ro(R)              ← force float64 C-contiguous (copy is fine, it's input)
   ├─ out = np.empty((N, N))  ← caller allocates; C++ never allocates for Python
   ├─ self._lib.qc_covariance(_buf(R), T, N, _buf(out))
   │     _buf() ASSERTS float64 + C-contiguous rather than coercing — a silent
   │     copy of an output array would be written to and then thrown away
   ├─ _check(rc, "qc_covariance")   ← int status → Python exception
   └─ return out                    ← same buffer C++ just filled
```

C++ side: [cpp/stats.cpp:27](cpp/stats.cpp#L27). Row-major `double*`, no
Python types, no allocation.

### Which C++ file holds which kernel

| Python call | C++ symbol | File |
|---|---|---|
| `engine.mean/covariance/correlation/portfolio_returns` | `qc_mean` … | [stats.cpp](cpp/stats.cpp) |
| `engine.rolling_std/equity_curve/drawdown/max_drawdown/hist_var/downside_deviation` | `qc_rolling_std` … | [timeseries.cpp](cpp/timeseries.cpp) |
| `engine.beta/risk_contribution` | `qc_beta`, `qc_risk_contribution` | [factor.cpp](cpp/factor.cpp) |
| `engine.random_portfolios/min_variance/max_sharpe/efficient_frontier` | `qc_random_portfolios` … | [frontier.cpp](cpp/frontier.cpp) |
| engine badge | `qc_version`, `qc_thread_count` | [build_info.cpp](cpp/build_info.cpp) |

Shared internals are header-only in [cpp/internal/](cpp/internal/): `rng.hpp`
(xoshiro256++), `linalg.hpp` (matrix-vector, spectral norm), `solver.hpp`
(simplex projections + FISTA).

**The NumPy path is the same API**, function for function —
[kernels_np.py](quantfolio/kernels_np.py). When the `.dll` isn't built,
`engine.covariance` simply *is* `kernels_np.covariance`.

---

## 7. Where to put a change

| You want to… | Touch |
|---|---|
| Add a benchmark index | `BENCHMARKS` in [config.py:110](quantfolio/config.py#L110) |
| Change a colour | [config.py:57](quantfolio/config.py#L57) — then re-run the validator, see [palette-validation.md](docs/palette-validation.md) |
| Change card/page styling | [assets/styles.css](assets/styles.css) |
| Add a new statistic | a `_section()` in [analytics.py](quantfolio/analytics.py) + its result dataclass |
| Add a new chart | a builder in [charts.py](quantfolio/charts.py) returning `Chart`, then call `_chart_card()` from a section in [app.py](app.py) |
| Add a new kernel | the matching `cpp/*.cpp` + `quantcore.h`, the `sigs` dict in [engine.py:115](quantfolio/engine.py#L115), a method on `NativeKernels`, the same function in [kernels_np.py](quantfolio/kernels_np.py), and a name in `_KERNEL_NAMES` |
| Change a default | [config.py:103](quantfolio/config.py#L103) onward |

---

## 8. Reading order, if you're starting cold

1. [config.py](quantfolio/config.py) — 135 lines, all constants. Sets vocabulary.
2. [data/](quantfolio/data/) — follow `load_market_data` top to bottom.
3. [analytics.py:297](quantfolio/analytics.py#L297) `compute()` — the spine. Then
   read the four `_section` helpers above it.
4. [charts.py:106](quantfolio/charts.py#L106) `cumulative_return` — the simplest
   builder; every other one follows its shape.
5. [app.py:429](app.py#L429) `main()` — see the whole thing wired together.
6. [engine.py](quantfolio/engine.py) and [cpp/](cpp/) last — they're an
   implementation detail of step 3, and the app runs identically without them.
