"""A small local parquet lake: raw -> curated, with idempotent writes.

Layout (medallion, scaled down to a laptop but the same shape as a real one):

    .data/
      raw/<source>/<symbol>/<ingest_date>.parquet   immutable, append-only
      curated/prices/<symbol>.parquet               as-traded OHLCV, upserted
      curated/actions/<symbol>.parquet              corporate actions, upserted
      manifests/<run_id>.json                       lineage for one run

Two properties matter more than the file format:

* **Raw is immutable.** It is the replay log. If a vendor restates a price,
  yesterday's partition still holds what we were told yesterday, so the change
  is a diff rather than an invisible rewrite.
* **Curated writes are idempotent.** Upsert keyed on session_date, fresh data
  wins. Re-running a day twice is a no-op, not a double-count -- the property
  every scheduled pipeline needs in order to be safely retryable.

Partitioning is by symbol here because the local dataset is small. At real
volume you would partition curated by (exchange, session_date) so a backfill
rewrites one date partition instead of every instrument file.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import (
    CACHE_COOLDOWN_HOURS,
    CACHE_STALENESS_DAYS,
    SETTLEMENT_UTC_HOUR,
)
from .calendar import expected_sessions
from .types import PriceFetch

__all__ = ["METADATA_COLUMNS", "VALUE_COLUMNS", "PriceStore", "StoreStats"]

#: Provenance carried alongside every curated row. Kept in curated (not only
#: raw) so a cache hit can restore how the data was sourced -- without it the
#: adjustment layer cannot know what the vendor had already applied.
METADATA_COLUMNS = ("_ingested_at", "_source", "_adjusted_for",
                    "_provisional")

VALUE_COLUMNS = ("open", "high", "low", "close", "volume")

#: Committed parquet for the default universe. A hosted demo whose provider is
#: rate-limited (Yahoo throttles datacenter IPs) would otherwise show an empty
#: page; seeding gives it real, dated data to render while still refetching
#: anything newer. The UI reports the vintage either way, so nothing is hidden.
SEED_DIR = Path(__file__).resolve().parents[2] / "sample_data"


@dataclass
class StoreStats:
    """What one write did. Persisted in the run manifest."""

    symbol: str
    rows_in: int
    rows_written: int
    rows_existing: int
    rows_changed: int
    raw_path: str
    content_hash: str


class PriceStore:
    """Filesystem-backed price lake."""

    def __init__(self, root: str | Path = ".data", seed: bool = True) -> None:
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.curated = self.root / "curated"
        self.manifests = self.root / "manifests"

        # Hosted platforms frequently mount a read-only filesystem (Cloud Run
        # is read-only outside /tmp; several PaaS images likewise). The cache is
        # an optimisation, not a requirement, so an unwritable root disables it
        # rather than taking the whole page down with a traceback.
        self.writable = True
        self.disabled_reason = ""
        try:
            for d in (self.raw, self.curated / "prices",
                      self.curated / "actions", self.manifests):
                d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.writable = False
            self.disabled_reason = str(exc)

        self.seeded = False
        if self.writable and seed:
            self.seeded = self._seed_from(SEED_DIR)

    def _seed_from(self, seed_dir: Path) -> bool:
        """Copy bundled sample data in, but only into an empty lake.

        Never overwrites: a real fetch always outranks the sample, and a
        returning user keeps whatever their own runs produced.
        """
        prices = self.curated / "prices"
        if not seed_dir.is_dir() or any(prices.glob("*.parquet")):
            return False
        try:
            for sub_dir in ("prices", "actions"):
                src = seed_dir / sub_dir
                if src.is_dir():
                    shutil.copytree(src, self.curated / sub_dir,
                                    dirs_exist_ok=True)
            return True
        except OSError:
            return False

    # -- paths ------------------------------------------------------------- #
    def _raw_path(self, source: str, symbol: str, ingest_date: dt.date) -> Path:
        p = self.raw / source / symbol
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{ingest_date:%Y-%m-%d}.parquet"

    def _prices_path(self, symbol: str) -> Path:
        return self.curated / "prices" / f"{symbol}.parquet"

    def _actions_path(self, symbol: str) -> Path:
        return self.curated / "actions" / f"{symbol}.parquet"

    # -- write ------------------------------------------------------------- #
    def write(self, fetch: PriceFetch) -> StoreStats:
        """Land one fetch: immutable raw partition, then idempotent upsert."""
        if not self.writable:
            return StoreStats(fetch.symbol, len(fetch.bars), 0, 0, 0, "", "")
        ingest_date = fetch.fetched_at.date()
        raw_path = self._raw_path(fetch.source, fetch.symbol, ingest_date)

        payload = fetch.bars.copy()
        payload["_ingested_at"] = fetch.fetched_at
        payload["_source"] = fetch.source
        payload["_adjusted_for"] = ",".join(sorted(fetch.adjusted_for))
        # A session fetched on its own date is still trading: the bar is
        # provisional and will move. Caching it as settled EOD is how a
        # number silently changes between two page loads.
        # Only the newest bar can still be trading, and only if we fetched it
        # before that session settled. Comparing dates alone would mark a bar
        # captured hours after the close as provisional.
        sessions = pd.DatetimeIndex(payload.index).date
        newest = sessions.max() if len(sessions) else None
        payload["_provisional"] = (
            (sessions == newest) & is_provisional(newest, fetch.fetched_at)
            if newest is not None else False)
        payload.to_parquet(raw_path)

        content_hash = hashlib.sha256(
            pd.util.hash_pandas_object(fetch.bars, index=True).values.tobytes()
        ).hexdigest()[:16]

        existing = self.read_prices(fetch.symbol)
        rows_existing = len(existing) if existing is not None else 0

        merged, changed = _upsert(existing, payload)
        merged.to_parquet(self._prices_path(fetch.symbol))

        if fetch.actions is not None and not fetch.actions.empty:
            prev_actions = self.read_actions(fetch.symbol)
            merged_actions, _ = _upsert(prev_actions, fetch.actions)
            merged_actions.to_parquet(self._actions_path(fetch.symbol))

        return StoreStats(fetch.symbol, len(fetch.bars), len(merged),
                          rows_existing, changed, str(raw_path), content_hash)

    # -- read -------------------------------------------------------------- #
    def read_prices(self, symbol: str) -> pd.DataFrame | None:
        if not self.writable:
            return None
        p = self._prices_path(symbol)
        return pd.read_parquet(p) if p.exists() else None

    def read_actions(self, symbol: str) -> pd.DataFrame | None:
        p = self._actions_path(symbol)
        return pd.read_parquet(p) if p.exists() else None

    def load(self, symbol: str, start: dt.date, end: dt.date) -> PriceFetch | None:
        """Serve a window from curated, or None if not fully covered.

        Deliberately strict: a partial cache hit returns None and triggers a
        refetch, rather than quietly serving a short window that the UI would
        then label with the user's requested range.
        """
        bars = self.read_prices(symbol)
        if bars is None or bars.empty:
            return None

        idx = pd.DatetimeIndex(bars.index)
        if idx.min() > pd.Timestamp(start) + pd.Timedelta(days=7):
            return None                      # cache starts too late to cover the window
        # Two conditions must agree before going back to the provider: the
        # calendar expects sessions we lack, AND we have not asked recently.
        # Without the second, a vendor lagging the calendar by a day makes
        # every render refetch and receive nothing new.
        if (_sessions_missing_at_end(idx.max().date(), end)
                and not _asked_recently(bars)):
            return None                      # cache stops short of the window

        window = bars.loc[str(start):str(end)]
        if window.empty:
            return None

        # Drop any provisional bar that has since settled -- it was captured
        # mid-session and is now wrong. Returning None forces a refetch of the
        # tail rather than serving a stale partial print as final.
        prov = window.get("_provisional")
        if prov is not None and bool(prov.iloc[-1]):
            last_session = pd.DatetimeIndex(window.index)[-1].date()
            if last_session < dt.date.today():
                return None

        actions = self.read_actions(symbol)
        if actions is None:
            actions = pd.DataFrame(columns=["dividend", "split_ratio"],
                                   index=pd.DatetimeIndex([], name="ex_date"))

        ingested = bars.get("_ingested_at")
        fetched_at = (pd.Timestamp(ingested.max()).to_pydatetime()
                      if ingested is not None and len(ingested)
                      else dt.datetime.now(dt.UTC))
        source = str(bars["_source"].iloc[-1]) if "_source" in bars else "cache"

        flag = window.get("_adjusted_for")
        adjusted_for = frozenset(
            t for t in str(flag.iloc[-1]).split(",") if t
        ) if flag is not None and len(flag) else frozenset()

        cols = [c for c in VALUE_COLUMNS if c in window.columns]
        return PriceFetch(symbol, source, fetched_at, window[cols], actions,
                          adjusted_for)

    def freshest_session(self, symbol: str) -> dt.date | None:
        bars = self.read_prices(symbol)
        if bars is None or bars.empty:
            return None
        return pd.DatetimeIndex(bars.index).max().date()

    # -- lineage ----------------------------------------------------------- #
    def write_manifest(self, run_id: str, manifest: dict) -> Path | None:
        if not self.writable:
            return None
        path = self.manifests / f"{run_id}.json"
        path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return path


def _asked_recently(window: pd.DataFrame) -> bool:
    """Whether the newest row was ingested inside the cooldown window."""
    ingested = window.get("_ingested_at")
    if ingested is None or not len(ingested):
        return False
    last = pd.Timestamp(ingested.max())
    if last.tzinfo is None:
        last = last.tz_localize(dt.UTC)
    return (pd.Timestamp.now(tz=dt.UTC) - last) < pd.Timedelta(
        hours=CACHE_COOLDOWN_HOURS)


def is_provisional(session: dt.date, fetched_at: dt.datetime) -> bool:
    """True when `session` had not settled by the time we fetched it."""
    settles = dt.datetime.combine(session, dt.time(SETTLEMENT_UTC_HOUR),
                                  tzinfo=dt.UTC)
    moment = fetched_at
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.UTC)
    return moment < settles


def _sessions_missing_at_end(cache_end: dt.date, wanted_end: dt.date) -> bool:
    """Whether trading sessions exist between the cache's last bar and the end
    of the requested window.

    Without this the cache is only ever checked for starting early enough, so a
    seeded or previously-populated lake would serve the same window forever and
    never pick up a new session.
    """
    if cache_end >= wanted_end:
        return False

    sessions, mode = expected_sessions(cache_end + dt.timedelta(days=1),
                                       wanted_end)
    if sessions is not None and mode.exact:
        # Exact answer: are there sessions we do not have?
        return len(sessions) > 0
    # No calendar: fall back to tolerating a long weekend or holiday cluster.
    return (wanted_end - cache_end).days > CACHE_STALENESS_DAYS


def _upsert(existing: pd.DataFrame | None,
            fresh: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Merge on the index, fresh wins. Returns (merged, rows_changed)."""
    fresh = fresh[~fresh.index.duplicated(keep="last")].sort_index()
    if existing is None or existing.empty:
        return fresh, 0

    existing = existing[~existing.index.duplicated(keep="last")].sort_index()
    shared = existing.index.intersection(fresh.index)

    changed = 0
    if len(shared):
        # Compare values only. `_ingested_at` differs on every write, so
        # including provenance would report the whole overlap as restated.
        cols = [c for c in fresh.columns
                if c in existing.columns and c not in METADATA_COLUMNS]
        if cols:
            a = existing.loc[shared, cols]
            b = fresh.loc[shared, cols]
            # A value that moved on a date we already stored is a vendor
            # restatement -- counted so the manifest records it.
            changed = int((~((a == b) | (a.isna() & b.isna()))).any(axis=1).sum())

    keep = existing.drop(index=shared, errors="ignore")
    merged = pd.concat([keep, fresh]).sort_index()
    return merged[~merged.index.duplicated(keep="last")], changed
