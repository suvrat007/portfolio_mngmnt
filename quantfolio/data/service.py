"""Orchestration: cache -> provider -> validate -> store -> adjust -> serve.

This is the only module that knows the order of operations. It is also the
error boundary: a provider outage becomes a `DataIssue` and an empty state,
never a traceback in the render path.
"""

from __future__ import annotations

import datetime as dt
import os
import uuid

import pandas as pd
import streamlit as st

from ..config import BENCHMARKS, MIN_OBSERVATIONS
from .adjust import adjusted_close
from .contracts import panel_truncation, validate
from .providers import ProviderError, get_provider
from .store import PriceStore, is_provisional
from .types import DataIssue, MarketData, PriceFetch, QualityReport, Severity, Vintage

__all__ = ["DEFAULT_STORE_ROOT", "load_market_data"]

#: Where the parquet lake lives. Overridable so a deployment can point it at
#: writable scratch space (Cloud Run and friends allow /tmp only).
DEFAULT_STORE_ROOT = os.environ.get("QUANTFOLIO_DATA_DIR", ".data")


def _gather(symbols: list[str], start: dt.date, end: dt.date, provider_name: str,
            store: PriceStore,
            issues: list[DataIssue]) -> tuple[dict[str, PriceFetch], bool, str]:
    """Serve what the store covers; fetch only the rest."""
    fetches: dict[str, PriceFetch] = {}
    missing: list[str] = []

    for sym in symbols:
        cached = store.load(sym, start, end)
        if cached is not None:
            fetches[sym] = cached
        else:
            missing.append(sym)

    from_cache = not missing
    source = "cache"

    if missing:
        provider = get_provider(provider_name)
        source = provider.name
        try:
            fresh = provider.fetch(missing, start, end)
        except ProviderError as exc:
            # The error boundary. Anything already cached still renders.
            issues.append(DataIssue("data feed", str(exc), Severity.ERROR))
            fresh = {}

        for sym, fetch in fresh.items():
            try:
                store.write(fetch)
            except Exception as exc:
                issues.append(DataIssue(
                    sym, f"cached copy could not be written: {exc}",
                    Severity.WARN))
            fetches[sym] = fetch

    return fetches, from_cache, source


@st.cache_data(ttl=60 * 30, show_spinner=False, max_entries=32)
def load_market_data(
    tickers: list[str],
    benchmark_label: str,
    start: dt.date,
    end: dt.date,
    *,
    as_of: dt.date | None = None,
    provider: str = "yfinance",
    store_root: str = DEFAULT_STORE_ROOT,
) -> MarketData | None:
    """Fetch, validate, adjust and align. ``None`` when nothing usable survives.

    `as_of` is the corporate-action cutoff; it defaults to `end`, so a request
    for a historical window reproduces regardless of when it is run.
    """
    run_id = uuid.uuid4().hex[:12]
    as_of = as_of or end
    benchmark_symbol = BENCHMARKS.get(benchmark_label, BENCHMARKS["Nifty 50"])
    wanted = [t for t in dict.fromkeys(tickers) if t]
    if not wanted:
        return None

    store = PriceStore(store_root)
    issues: list[DataIssue] = []
    if not store.writable:
        issues.append(DataIssue(
            "cache", "price cache is unavailable on this filesystem, so every "
                     "render refetches from the provider", Severity.INFO))
    all_symbols = [*wanted, benchmark_symbol]

    fetches, from_cache, _source = _gather(
        all_symbols, start, end, provider, store, issues)

    if benchmark_symbol not in fetches:
        issues.append(DataIssue(benchmark_symbol,
                                "benchmark returned no data for this range",
                                Severity.ERROR))
        return None

    # -- validate, then adjust as of the declared vintage ------------------ #
    quality: dict[str, QualityReport] = {}
    adjusted: dict[str, pd.Series] = {}
    traded: dict[str, pd.Series] = {}

    for sym in all_symbols:
        fetch = fetches.get(sym)
        if fetch is None or fetch.empty:
            issues.append(DataIssue(sym, "no price history in this date range"))
            continue

        series = adjusted_close(fetch.bars, fetch.actions, as_of=as_of,
                                adjusted_for=fetch.adjusted_for)
        report = validate(fetch, series)
        quality[sym] = report

        if not report.ok:
            reason = "; ".join(c.detail for c in report.blocking)
            issues.append(DataIssue(sym, reason, Severity.ERROR))
            continue

        for check in report.failed:
            if check.severity is Severity.WARN:
                issues.append(DataIssue(sym, check.detail, Severity.WARN))

        adjusted[sym] = series
        traded[sym] = fetch.bars["close"].astype(float)

    usable = [s for s in wanted if s in adjusted]
    if not usable or benchmark_symbol not in adjusted:
        return None

    # -- align on one calendar --------------------------------------------- #
    first_valid = {s: pd.DatetimeIndex(adjusted[s].index).min() for s in usable}

    panel = pd.DataFrame({s: adjusted[s] for s in [*usable, benchmark_symbol]})
    panel = panel.loc[str(start):str(end)].dropna(how="any")

    if len(panel) < MIN_OBSERVATIONS:
        issues.append(DataIssue(
            "portfolio",
            f"only {len(panel)} sessions overlap across all holdings "
            f"(need {MIN_OBSERVATIONS}) - try a longer range or fewer names"))
        return None

    # An inner join truncates every symbol to the shortest history. Say so.
    for sym, lost in panel_truncation(first_valid, panel.index[0]):
        issues.append(DataIssue(
            sym, f"history starts {lost} days after the requested window, "
                 f"which truncates every holding to the common range",
            Severity.WARN))

    prices = panel[usable]
    benchmark_prices = panel[benchmark_symbol]
    returns = prices.pct_change().dropna(how="any")
    benchmark_returns = benchmark_prices.pct_change().reindex(returns.index)

    traded_panel = pd.DataFrame(
        {s: traded[s] for s in usable}).reindex(panel.index)

    fetched_at = max((f.fetched_at for f in fetches.values()),
                     default=dt.datetime.now(dt.UTC))
    # Same rule the store uses when deciding what to cache -- one definition,
    # or the badge and the cache disagree about whether a bar has settled.
    last_session = panel.index[-1].date()
    provisional = is_provisional(last_session, fetched_at)
    if provisional:
        issues.append(DataIssue(
            "market data",
            f"{last_session:%d %b %Y} was still trading when captured; that "
            f"session's figures will change before settlement",
            Severity.INFO))

    vintage = Vintage(
        as_of=as_of,
        fetched_at=fetched_at,
        sources=tuple(sorted({f.source for f in fetches.values()})),
        rows_ingested=int(sum(len(f.bars) for f in fetches.values())),
        from_cache=from_cache,
        provisional=provisional,
    )

    manifest = {
        "run_id": run_id,
        "requested": {"tickers": wanted, "benchmark": benchmark_label,
                      "start": start, "end": end, "as_of": as_of},
        "resolved": {"symbols": usable, "benchmark_symbol": benchmark_symbol,
                     "sessions": len(panel),
                     "window": [str(panel.index[0].date()),
                                str(panel.index[-1].date())]},
        "vintage": {"as_of": as_of, "fetched_at": fetched_at,
                    "sources": list(vintage.sources), "from_cache": from_cache,
                    "provisional_last_session": provisional},
        "quality": {s: [{"check": c.name, "status": c.status,
                         "detail": c.detail, "n": c.n_affected}
                        for c in r.checks] for s, r in quality.items()},
        "issues": [{"symbol": i.symbol, "severity": i.severity.value,
                    "reason": i.reason} for i in issues],
    }
    store.write_manifest(run_id, manifest)

    return MarketData(
        prices=prices,
        prices_traded=traded_panel,
        returns=returns,
        benchmark_prices=benchmark_prices,
        benchmark_returns=benchmark_returns,
        benchmark_label=benchmark_label,
        benchmark_symbol=benchmark_symbol,
        vintage=vintage,
        issues=issues,
        quality=quality,
    )
