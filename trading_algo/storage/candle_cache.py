from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from ..exchange.base import ExchangeAdapter
from ..utils import interval_to_ms, normalize_interval, now_ms


class CandleHistoryUnavailable(RuntimeError):
    """Required closed history is incomplete; retry without trading."""


class ClosedCandleCache:
    """
    Persist a bounded window of closed candles and fetch only missing history.

    Each cache file must have one writer. The lock protects operations through
    this instance, not independent processes or independently configured writers.

    Cache ingestion is independent of trading progress. Replaying a trading
    decision must not ingest its candle again.

    Returned DataFrames are copies and may be modified by callers.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: Path,
        *,
        symbol: str,
        interval: str,
        market_type: str,
        exchange_url: str,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.symbol = symbol
        self.interval = normalize_interval(interval)
        self.step_ms = interval_to_ms(self.interval)
        if self.step_ms <= 0:
            raise ValueError("interval must have a positive duration")

        self._identity = json.dumps(
            {
                "schema_version": self.SCHEMA_VERSION,
                "symbol": symbol,
                "interval": self.interval,
                "market_type": market_type,
                "exchange_url": exchange_url.rstrip("/"),
            },
            sort_keys=True,
        )
        self._lock = threading.RLock()
        self._snapshot: pd.DataFrame | None = None
        self._snapshot_key: tuple[int, int] | None = None

    def recent_closed(
        self,
        adapter: ExchangeAdapter,
        *,
        lookback: int,
        current_time_ms: int | None = None,
    ) -> pd.DataFrame:
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
            raise ValueError("lookback must be a positive integer")

        cutoff = (now_ms() if current_time_ms is None else int(current_time_ms)) - 1

        with (
            self._lock,
            closing(sqlite3.connect(self.path, timeout=30.0)) as connection,
        ):
            self._initialize(connection)

            capacity_row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'capacity'"
            ).fetchone()
            capacity = int(capacity_row[0]) if capacity_row else None

            latest = connection.execute(
                """
                SELECT open_time, close_time
                FROM candles
                ORDER BY open_time DESC
                LIMIT 1
                """
            ).fetchone()

            if latest is not None and cutoff < latest[1]:
                raise CandleHistoryUnavailable(
                    "Local time precedes the latest cached candle close"
                )

            missing_count = (
                (cutoff - latest[1]) // self.step_ms if latest is not None else 0
            )

            bootstrap = (
                latest is None
                or capacity is None
                or lookback > capacity
                or missing_count >= lookback
            )
            wrote_candles = False

            if bootstrap:
                fetched = adapter.get_recent_closed_klines(
                    self.symbol,
                    self.interval,
                    lookback=lookback,
                )
                incoming = self._normalize(fetched, cutoff)

                if incoming.empty:
                    if latest is not None:
                        raise CandleHistoryUnavailable(
                            "Exchange returned no closed candles while rebuilding history"
                        )
                    return incoming

                self._require_current(incoming, cutoff)
                self._store(connection, incoming, lookback)
                wrote_candles = True

            elif missing_count > 0:
                expected_open = latest[0] + self.step_ms
                fetched = adapter.get_historical_klines(
                    symbol=self.symbol,
                    interval=self.interval,
                    start_time=expected_open,
                    end_time=cutoff,
                )
                incoming = self._normalize(fetched, cutoff)

                if incoming.empty:
                    raise CandleHistoryUnavailable(
                        f"No closed candles returned from open_time={expected_open}"
                    )

                if int(incoming.iloc[0]["open_time"]) != expected_open:
                    raise CandleHistoryUnavailable(
                        f"Missing candle at open_time={expected_open}"
                    )

                expected_latest_open = latest[0] + missing_count * self.step_ms
                if int(incoming.iloc[-1]["open_time"]) != expected_latest_open:
                    raise CandleHistoryUnavailable(
                        "Exchange has not returned all newly closed candles"
                    )

                self._store(connection, incoming, lookback)
                wrote_candles = True

            elif capacity != lookback:
                # A smaller requested window needs pruning, not another download.
                with connection:
                    self._prune(connection, lookback)
                    self._set_capacity(connection, lookback)
                self._snapshot = None
                self._snapshot_key = None

            if wrote_candles:
                self._snapshot = None
                self._snapshot_key = None

            newest = connection.execute(
                """
                SELECT open_time
                FROM candles
                ORDER BY open_time DESC
                LIMIT 1
                """
            ).fetchone()
            if newest is None:
                return pd.DataFrame()

            snapshot_key = (lookback, int(newest[0]))
            if self._snapshot is None or self._snapshot_key != snapshot_key:
                rows = connection.execute(
                    """
                    SELECT payload
                    FROM candles
                    ORDER BY open_time DESC
                    LIMIT ?
                    """,
                    (lookback,),
                ).fetchall()

                self._snapshot = pd.DataFrame(
                    [json.loads(row[0]) for row in reversed(rows)]
                )
                self._snapshot_key = snapshot_key

            return self._snapshot.copy()

    def _initialize(self, connection: sqlite3.Connection) -> None:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    open_time INTEGER PRIMARY KEY,
                    close_time INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )

            identity_row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'identity'"
            ).fetchone()

            if identity_row is None or identity_row[0] != self._identity:
                # Candle history is derived data. An incompatible cache can be
                # rebuilt without modifying positions or trade-processing state.
                connection.execute("DELETE FROM candles")
                connection.execute("DELETE FROM metadata")
                connection.execute(
                    "INSERT INTO metadata(key, value) VALUES ('identity', ?)",
                    (self._identity,),
                )
                self._snapshot = None
                self._snapshot_key = None

    def _normalize(self, candles: pd.DataFrame, cutoff: int) -> pd.DataFrame:
        if candles.empty:
            return candles.copy()

        required = {"open_time", "close_time", "open", "high", "low", "close", "volume"}
        missing = required - set(candles.columns)
        if missing:
            raise ValueError(
                f"missing cached candle columns: {', '.join(sorted(missing))}"
            )

        df = candles.copy()

        for column in ("open_time", "close_time"):
            values = df[column].to_numpy(dtype=float)
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.floor(values)).all()
            ):
                raise ValueError(f"{column} must contain integer milliseconds")
            df[column] = values.astype(np.int64)

        df = (
            df.loc[df["close_time"] <= cutoff]
            .sort_values("open_time")
            .reset_index(drop=True)
        )
        if df.empty:
            return df

        for column in ("open", "high", "low", "close", "volume"):
            values = df[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{column} must contain finite values")
            if column == "volume":
                if (values < 0).any():
                    raise ValueError("volume must be non-negative")
            elif (values <= 0).any():
                raise ValueError(f"{column} must contain positive prices")
            df[column] = values

        if (
            (df["high"] < df[["open", "close"]].max(axis=1))
            | (df["low"] > df[["open", "close"]].min(axis=1))
            | (df["high"] < df["low"])
        ).any():
            raise ValueError("invalid candle high/low bounds")

        open_times = df["open_time"].to_numpy(dtype=np.int64)
        close_times = df["close_time"].to_numpy(dtype=np.int64)

        if not np.equal(close_times - open_times + 1, self.step_ms).all():
            raise ValueError("candle duration does not match the cache interval")

        if len(df) > 1 and not np.equal(np.diff(open_times), self.step_ms).all():
            raise CandleHistoryUnavailable(
                "Returned history contains duplicate or missing candles"
            )

        return df

    def _require_current(self, candles: pd.DataFrame, cutoff: int) -> None:
        latest_close = int(candles.iloc[-1]["close_time"])
        if latest_close + self.step_ms <= cutoff:
            raise CandleHistoryUnavailable(
                "Bootstrap history does not include the latest closed candle"
            )

    def _store(
        self,
        connection: sqlite3.Connection,
        candles: pd.DataFrame,
        lookback: int,
    ) -> None:
        records = [
            (
                int(row["open_time"]),
                int(row["close_time"]),
                json.dumps(row, separators=(",", ":"), allow_nan=False),
            )
            for row in candles.to_dict(orient="records")
        ]

        with connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO candles(open_time, close_time, payload)
                VALUES (?, ?, ?)
                """,
                records,
            )
            self._prune(connection, lookback)
            self._set_capacity(connection, lookback)

    @staticmethod
    def _prune(connection: sqlite3.Connection, lookback: int) -> None:
        connection.execute(
            """
            DELETE FROM candles
            WHERE open_time < (
                SELECT MIN(open_time)
                FROM (
                    SELECT open_time
                    FROM candles
                    ORDER BY open_time DESC
                    LIMIT ?
                )
            )
            """,
            (lookback,),
        )

    @staticmethod
    def _set_capacity(connection: sqlite3.Connection, lookback: int) -> None:
        connection.execute(
            """
            INSERT INTO metadata(key, value)
            VALUES ('capacity', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(lookback),),
        )
