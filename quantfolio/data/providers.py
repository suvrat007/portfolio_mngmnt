"""Price providers behind one interface.

The point of the Protocol is that yfinance is *an* implementation, not the
data model. A production swap to an NSE feed, Refinitiv or an internal
market-data service is a new class here and nothing else.

Every provider returns as-traded prices plus corporate actions. Providers must
not return adjusted prices: adjustment is a derivation with a vintage, and
baking it into ingestion is what makes historical numbers drift.
"""

from __future__ import annotations

import datetime as dt
import warnings
from typing import Protocol, runtime_checkable

import pandas as pd

from .types import PriceFetch

__all__ = ["PriceProvider", "ProviderError", "YFinanceProvider", "get_provider"]

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
ACTION_COLUMNS = ["dividend", "split_ratio"]


class ProviderError(RuntimeError):
    """Provider could not serve the request. Always caught by the service."""


@runtime_checkable
class PriceProvider(Protocol):
    name: str

    def fetch(self, symbols: list[str], start: dt.date,
              end: dt.date) -> dict[str, PriceFetch]:
        """As-traded bars + corporate actions, keyed by symbol.

        Must not raise for individual bad symbols -- omit them and let the
        service report them. Raise ProviderError only when the whole request
        failed (network, auth, rate limit).
        """
        ...


def _empty_actions() -> pd.DataFrame:
    return pd.DataFrame(columns=ACTION_COLUMNS,
                        index=pd.DatetimeIndex([], name="ex_date"))


class YFinanceProvider:
    """Yahoo Finance via `yfinance`.

    Fine for development. It is a scraped, unsupported endpoint with no SLA and
    no support contract, so it is not a source of record for a regulated
    entity -- which is exactly why it sits behind this interface.

    Convention worth knowing: with `auto_adjust=False` Yahoo still returns a
    SPLIT-adjusted close; only dividends are left out. Hence `adjusted_for`
    below -- without it the adjustment layer applies splits a second time.
    """

    name = "yfinance"
    #: Yahoo pre-applies splits to Close even when auto_adjust is off.
    adjusted_for = frozenset({"split"})

    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout

    def fetch(self, symbols: list[str], start: dt.date,
              end: dt.date) -> dict[str, PriceFetch]:
        import yfinance as yf

        fetched_at = dt.datetime.now(dt.UTC)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = yf.download(
                    symbols,
                    start=start,
                    # Yahoo's end is exclusive; +1 day makes the user's end inclusive.
                    end=end + dt.timedelta(days=1),
                    auto_adjust=False,   # as-traded; we adjust ourselves, with a vintage
                    actions=True,        # dividends + splits, needed for that adjustment
                    progress=False,
                    threads=True,
                    timeout=self.timeout,
                )
        except Exception as exc:
            raise ProviderError(f"yfinance request failed: {exc}") from exc

        if raw is None or raw.empty:
            return {}
        return self._split_by_symbol(raw, symbols, fetched_at)

    def _split_by_symbol(self, raw: pd.DataFrame, symbols: list[str],
                         fetched_at: dt.datetime) -> dict[str, PriceFetch]:
        """Unpack the (field, symbol) frame into one PriceFetch per symbol.

        yfinance returns a 2-level column index whenever `actions=True`, but
        the single-symbol shape has flipped between releases, so both are
        handled rather than assumed.
        """
        out: dict[str, PriceFetch] = {}
        multi = isinstance(raw.columns, pd.MultiIndex)

        for sym in symbols:
            try:
                frame = raw.xs(sym, axis=1, level=1) if multi else raw
            except KeyError:
                continue

            cols = {c.lower(): c for c in frame.columns}
            if "close" not in cols:
                continue

            bars = pd.DataFrame(index=pd.DatetimeIndex(frame.index, name="session_date"))
            for want in BAR_COLUMNS:
                src = cols.get(want)
                bars[want] = frame[src] if src else pd.NA
            bars = bars.apply(pd.to_numeric, errors="coerce").dropna(subset=["close"])

            actions = _empty_actions()
            div_col, spl_col = cols.get("dividends"), cols.get("stock splits")
            if div_col is not None or spl_col is not None:
                div = frame[div_col] if div_col else 0.0
                spl = frame[spl_col] if spl_col else 0.0
                acts = pd.DataFrame({"dividend": div, "split_ratio": spl})
                acts = acts.apply(pd.to_numeric, errors="coerce").fillna(0.0)
                acts = acts[(acts["dividend"] != 0.0) | (acts["split_ratio"] != 0.0)]
                acts.index = pd.DatetimeIndex(acts.index, name="ex_date")
                actions = acts

            if not bars.empty:
                out[sym] = PriceFetch(sym, self.name, fetched_at, bars,
                                      actions, self.adjusted_for)
        return out


_REGISTRY: dict[str, type] = {"yfinance": YFinanceProvider}


def get_provider(name: str = "yfinance", **kwargs) -> PriceProvider:
    try:
        return _REGISTRY[name](**kwargs)
    except KeyError as exc:
        raise ProviderError(
            f"unknown provider {name!r}; available: {sorted(_REGISTRY)}") from exc
