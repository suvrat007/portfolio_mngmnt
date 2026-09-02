# Quantfolio

**Portfolio risk and mean-variance analytics for NSE-listed equities.**
Streamlit dashboard over a C++ quant core and a reproducible data pipeline.

[![CI](https://github.com/suvrat007/portfolio_mngmnt/actions/workflows/ci.yml/badge.svg)](https://github.com/suvrat007/portfolio_mngmnt/actions/workflows/ci.yml)

`Python` · `C++17` · `NumPy` · `pandas` · `Plotly` · `Streamlit` · `Parquet` ·
`ctypes` · `pytest` · `GitHub Actions` · `Docker`

![Efficient frontier](docs/screenshots/04-frontier.png)

---

## In one screen

- **C++ kernels behind a C ABI**, bound with `ctypes` — plus a NumPy fallback
  with identical signatures. The app runs either way and names the live engine
  in the header.
- **A real data pipeline**, not a `yfinance` call in the render path: provider
  interface → parquet lake → 9 quality gates → point-in-time corporate actions.
- **Claims are measured, not asserted.** Every performance and statistical
  number below came from a benchmark that is in the repo.
- **102 tests** — cross-method against SciPy, invariants, C++/NumPy parity,
  pinned golden values. CI runs them on 3 OSes × 2 Python versions.
- **Bugs found by design, not luck.** A quality gate caught a corporate-action
  bug that would have corrupted every statistic on any stock that split.

---

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py          # works immediately, on the NumPy engine
python cpp/build.py           # optional: build the C++ core
```

Deploying? → [docs/deployment.md](docs/deployment.md). Not Vercel — Streamlit
needs a persistent WebSocket.

---

## What's on the page

| Section | Contents |
|---|---|
| **1 · Overview** | Total & annualised return, volatility, Sharpe, Sortino, max drawdown; cumulative return vs benchmark; allocation |
| **2 · Risk** | Historical VaR & CVaR (with tail depth), drawdown curve, rolling volatility, return distribution |
| **3 · Holdings** | Correlation matrix, Euler risk decomposition, per-holding beta |
| **4 · Frontier** | Monte-Carlo cloud, solved long-only frontier, capital market line, three marked optima |

Every chart has a table view behind it — no value is reachable only by colour.

| | |
|---|---|
| ![Overview](docs/screenshots/01-overview.png) | ![Risk](docs/screenshots/02-risk.png) |
| ![Holdings](docs/screenshots/03-holdings.png) | ![Frontier](docs/screenshots/04-frontier.png) |

---

## For reviewers — five things worth a look

| What | Where | Why |
|---|---|---|
| **A bug the design caught** | [`contracts.py`](quantfolio/data/contracts.py) | Yahoo's "unadjusted" close is *already* split-adjusted. Re-applying a 1:2 bonus turned a +0.49% day into **+101%**. The quality gate found it, not me. |
| **A 380× fix, measured** | [`kernels_np.py`](quantfolio/kernels_np.py) | Frontier solve took **57s**. Closed-form projection + a stopping test on the objective → **150ms**. Both reasons documented in place. |
| **An assumption made explicit** | [`analytics.py`](quantfolio/analytics.py) | `R @ w` silently assumes *daily* rebalancing — worth **1.5 pts** of return and **3,400%** annual turnover. Now a user choice with a cost in bps. |
| **A claim I disproved** | [`estimators.py`](quantfolio/estimators.py) | Shrinkage helps 1.6% at T/N=1.5 and **0.1% at T/N=12**. Shipped as an option, off by default, with the honest table in the README. |
| **Two engines, one API** | [`engine.py`](quantfolio/engine.py) · [`cpp/`](cpp/) | C ABI + `ctypes`, no pybind11. Parity pinned by tests; CI fails if the core doesn't build. |

Start with **[docs/how-it-works.md](docs/how-it-works.md)** — a traced
walkthrough with real values at every stage.

---

## Architecture

```
app.py                  Streamlit page — layout and wiring only
quantfolio/
  ui.py                 cards, metrics, inline SVG icons
  charts.py             Plotly figures + their table twins
  analytics.py          domain calculations, one bundle per render
  estimators.py         covariance estimators (sample, Ledoit–Wolf)
  data/                 the ingest pipeline
    providers.py          PriceProvider protocol; yfinance is one impl
    store.py              parquet lake: immutable raw, idempotent curated
    contracts.py          data-quality gates
    adjust.py             corporate actions, applied as of a vintage
    calendar.py           NSE session coverage
    service.py            orchestration + the error boundary
  engine.py             backend dispatch (ctypes → native, else NumPy)
  kernels_np.py         reference/fallback NumPy kernels
cpp/                    one translation unit per feature + header-only internals
tests/                  parity · data · estimators · regression
```

**Data flows one way.** `charts` never fetches, `analytics` never draws, `app`
never calculates.

---

## The data pipeline

| Stage | What it guarantees |
|---|---|
| **Provider** | Returns *as-traded* bars + corporate actions, never a pre-adjusted series. Each provider declares what the vendor already applied. |
| **Store** | `raw/` immutable (the replay log); `curated/` upserted idempotently — re-running a day is a no-op, restatements are counted. Warm loads ~15× faster than network. |
| **Contracts** | 9 gates: history, duplicates, nulls, non-positive prices, extreme returns, stale runs, volume, session coverage. ERROR drops, WARN reports. |
| **Adjust** | Corporate actions applied as of an explicit `as_of`. Reconciles against an independent adjusted series to **~2e-07**. |
| **Vintage** | Every render records source, fetch time, action cutoff, and whether the last bar had settled. Shown in the header. |

A session still trading when captured is marked **provisional** and never cached
as settled — caching a partial print is how a number silently changes between
two page loads.

---

## The quant core

- **Monte-Carlo** — weights from normalised Exp(1) (a true Dirichlet), not
  normalised uniforms, which bunch the cloud near equal weight. Seeded per
  block, so the cloud depends on the seed alone — not the core count.
- **Optimisers** — FISTA over exact projections. Max-Sharpe uses the
  homogenising substitution to turn a non-convex ratio into a convex QP.
- **Frontier** — traced as a locus of tangency portfolios over a swept `r_f`.
  One solver draws the whole curve, already ordered.
- **Constraints** — weight caps; min-variance takes an exact capped projection,
  max-Sharpe optimises the ratio directly. Both pinned against SLSQP
  (worst shortfall **3.6e-15** over 12 random universes).
- **Shrinkage** — Ledoit–Wolf, optional. Measured out-of-sample:

  | T/N | 1.5 | 2.0 | 4.0 | 12.5 |
  |---|---|---|---|---|
  | improvement | 1.6% | 1.0% | 0.5% | 0.1% |

  It helps where theory says and nowhere else, so it is **off by default** and
  the UI shows T/N and δ rather than switching silently.

---

## Conventions

| Quantity | Definition |
|---|---|
| Returns | simple daily; equity curves compound them |
| Annualised volatility | daily σ × √252 |
| Annualised return (tiles) | CAGR over the window |
| Sharpe / Sortino | daily *excess* returns vs a compounded `r_f`, × √252 |
| Frontier axes | classical mean-variance: μ × 252, Σ × 252 |
| Monthly VaR | overlapping 21-day compounded returns |
| Rebalancing | explicit; defaults to buy & hold, costs charged on turnover |
| Covariance | sample by default; Ledoit–Wolf optional |

Sharpe is deliberately **not** `(CAGR − r_f)/σ` — the two differ by the
geometric-vs-arithmetic drag. Both are right; they answer different questions.

---

## Tests

```bash
python -m pytest tests -q        # 102 tests
```

| Kind | Catches |
|---|---|
| **Cross-method** | Optimisers vs SciPy SLSQP — a bug duplicated across both of *my* implementations |
| **Invariants** | Risk shares sum to 1, frontier monotone and dominates every draw, CVaR ≥ VaR, β of the benchmark against itself is exactly 1 |
| **Native parity** | C++ vs NumPy; VaR to `rel=1e-14` |
| **Golden values** | Pinned metrics — a refactor that moves Sharpe 1.20 → 1.14 fails instead of passing |

The 8 parity tests need a C++ toolchain, so they skip on most laptops. CI builds
the core and **fails the job if it didn't build**, so they cannot skip green.

---

## Limits — stated, not hidden

- **Yahoo Finance is not a source of record** — scraped, unsupported, no SLA.
  Fine for a demo; it sits behind `PriceProvider` for exactly that reason.
- **Optimal weights are in-sample.** Long-only mean-variance on a short window
  routinely produces corner solutions. Treat them as a diagnostic of distance
  from the frontier, not a recommendation.
- **Holdings and benchmark are inner-joined** onto one calendar first — NSE
  holidays differ enough between an index and its constituents to skew a
  correlation matrix.
- **Chart colours are validated, not chosen** — see
  [docs/palette-validation.md](docs/palette-validation.md). The frontier stops
  at three hues because a fourth fails colour-blind separation.
- This is an analytical tool, **not investment advice**.

---

## Docs

| | |
|---|---|
| [docs/how-it-works.md](docs/how-it-works.md) | The logic: what each stage does to the data, and why |
| [docs/data-flow.md](docs/data-flow.md) | The call graph: every number traced from network to screen |
| [docs/deployment.md](docs/deployment.md) | Hosting options and why not serverless |
| [docs/palette-validation.md](docs/palette-validation.md) | Recorded colour-validator output |

MIT licensed.
