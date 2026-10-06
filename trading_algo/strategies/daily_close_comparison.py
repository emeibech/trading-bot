from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import numpy as np
import pandas as pd

from ..models import (
    ActionKind,
    Position,
    PositionSide,
    Signal,
    StrategyAction,
    StrategyDecision,
)
from ..utils import interval_to_ms
from .base import Strategy

_DAY_MS = 86_400_000


@dataclass
class DailyCloseComparisonStrategy(Strategy):
    """
    Compare completed UTC daily closes and retain the last decisive direction.

    Parameters use fractional values:
        threshold=0.001       -> 0.1% daily change
        stop_loss_pct=0.02    -> 2% adverse price movement
        take_profit_pct=0.04  -> 4% favorable price movement

    prepare() is causal and does not mutate strategy state. It requires
    chronological, contiguous, closed Binance-style candles.

    decide() remembers decisive regimes observed during a session, preserving
    hysteresis when an older regime-setting day leaves the live candle window.
    That memory is not persisted across process/session restarts. At startup,
    an inconclusive fetched history leaves the strategy neutral; existing
    positions remain open unless a protective exit or decisive regime applies.

    Protective exits use candle closes, not intrabar prices. An active regime
    can cause re-entry on the candle after a protective exit.
    """

    threshold: float = 0.0
    stop_loss_pct: float = 0.0
    take_profit_pct: float = 0.0

    _remembered_direction: int = field(default=0, init=False, repr=False)
    _remembered_regime_time: int = field(default=-1, init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("threshold", "stop_loss_pct", "take_profit_pct"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")
            setattr(self, name, float(value))

        for name in ("stop_loss_pct", "take_profit_pct"):
            if getattr(self, name) >= 1:
                raise ValueError(f"{name} must be less than 1; use 0.02 for 2%")

    @property
    def name(self) -> str:
        return "daily_close_comparison"

    def warmup_bars(self) -> int:
        # Readiness depends on completed calendar days, not a fixed base-bar count.
        return 0

    def lookback_bars(self, interval: str) -> int:
        base_ms = interval_to_ms(interval)
        self._validate_duration(base_ms)

        # Three days plus a candle cover two complete days regardless of the
        # window's alignment. Longer-lived regimes are remembered by decide().
        return 3 * (_DAY_MS // base_ms) + 1

    @staticmethod
    def _validate_duration(base_ms: int) -> None:
        if base_ms <= 0 or base_ms > _DAY_MS or _DAY_MS % base_ms:
            raise ValueError(
                "DailyCloseComparisonStrategy requires an intraday or 1d "
                "interval that divides a UTC day"
            )

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()
        df["daily_close"] = np.nan
        df["previous_daily_close"] = np.nan
        df["daily_close_diff"] = np.nan
        df["daily_direction"] = np.zeros(len(df), dtype=np.int8)
        df["daily_regime_time"] = np.nan

        if df.empty:
            return df

        base_ms = self._validate_candles(df)
        open_times = df["open_time"].to_numpy(dtype=np.int64)
        close_times = df["close_time"].to_numpy(dtype=np.int64)

        work = pd.DataFrame(
            {
                "day": (open_times // _DAY_MS) * _DAY_MS,
                "open_time": open_times,
                "close_time": close_times,
                "close": df["close"].to_numpy(dtype=float),
            }
        )
        daily = work.groupby("day", sort=True).agg(
            open_time=("open_time", "first"),
            close_time=("close_time", "last"),
            close=("close", "last"),
            constituent_count=("open_time", "size"),
        )

        day_starts = daily.index.to_numpy(dtype=np.int64)
        complete = (
            (daily["constituent_count"].to_numpy() == _DAY_MS // base_ms)
            & (daily["open_time"].to_numpy() == day_starts)
            & (daily["close_time"].to_numpy() == day_starts + _DAY_MS - 1)
        )
        daily = daily.loc[complete].reset_index(drop=True)

        if len(daily) < 2:
            return df

        previous_close = daily["close"].shift(1)
        close_diff = (daily["close"] - previous_close) / previous_close

        # NaN means "no new direction": retain the previous decisive direction.
        updates = pd.Series(
            np.select(
                [
                    close_diff.to_numpy() > self.threshold,
                    close_diff.to_numpy() < -self.threshold,
                ],
                [1.0, -1.0],
                default=np.nan,
            ),
            index=daily.index,
        )
        direction = updates.ffill().fillna(0).to_numpy(dtype=np.int8)
        regime_time = (
            daily["close_time"].where(updates.notna()).ffill().to_numpy(dtype=float)
        )

        available_at = daily["close_time"].to_numpy(dtype=np.int64)
        daily_indices = np.searchsorted(available_at, close_times, side="right") - 1
        has_daily_value = daily_indices >= 0
        selected = daily_indices[has_daily_value]

        for column, values in (
            ("daily_close", daily["close"].to_numpy(dtype=float)),
            ("previous_daily_close", previous_close.to_numpy(dtype=float)),
            ("daily_close_diff", close_diff.to_numpy(dtype=float)),
            ("daily_regime_time", regime_time),
        ):
            aligned = np.full(len(df), np.nan)
            aligned[has_daily_value] = values[selected]
            df[column] = aligned

        aligned_direction = np.zeros(len(df), dtype=np.int8)
        aligned_direction[has_daily_value] = direction[selected]
        df["daily_direction"] = aligned_direction

        return df

    def _validate_candles(self, df: pd.DataFrame) -> int:
        required = {"open_time", "close_time", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"missing candle columns: {', '.join(sorted(missing))}")

        for column in ("open_time", "close_time"):
            values = df[column].to_numpy(dtype=float)
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.floor(values)).all()
            ):
                raise ValueError(f"{column} must contain integer epoch milliseconds")

        closes = df["close"].to_numpy(dtype=float)
        if not np.isfinite(closes).all() or (closes <= 0).any():
            raise ValueError("close must contain positive finite prices")

        open_times = df["open_time"].to_numpy(dtype=np.int64)
        close_times = df["close_time"].to_numpy(dtype=np.int64)
        durations = close_times - open_times + 1

        base_ms = int(durations[0])
        self._validate_duration(base_ms)

        if not np.equal(durations, base_ms).all():
            raise ValueError("candles must have a uniform duration")

        if (open_times % base_ms != 0).any():
            raise ValueError("candles must be UTC-aligned")

        if len(df) > 1 and not np.equal(np.diff(open_times), base_ms).all():
            raise ValueError(
                "candles must be chronological, unique, and contiguous; "
                "repair missing candles before preparing the strategy"
            )

        return base_ms

    def _resolve_direction(self, row: pd.Series) -> int:
        timestamp = int(row["close_time"])
        direction = int(row["daily_direction"])
        regime_time = row["daily_regime_time"]

        if direction != 0 and pd.notna(regime_time):
            regime_time = int(regime_time)

            if (
                self._remembered_regime_time <= timestamp
                and self._remembered_regime_time > regime_time
            ):
                return self._remembered_direction

            if regime_time >= self._remembered_regime_time:
                self._remembered_direction = direction
                self._remembered_regime_time = regime_time

            return direction

        # A cached future decision must not influence an earlier evaluated row.
        if self._remembered_regime_time <= timestamp:
            return self._remembered_direction

        return 0

    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        row = prepared.iloc[idx]
        timestamp = int(row["close_time"])
        close_price = float(row["close"])
        direction = self._resolve_direction(row)

        decision = StrategyDecision(
            signal=Signal.HOLD,
            actions=[],
            momentum=None,
            buy_level=None,
            sell_level=None,
        )

        def action(kind: ActionKind, reason: str, signal: Signal) -> StrategyAction:
            return StrategyAction(
                kind=kind,
                reason=reason,
                signal=signal,
                timestamp=timestamp,
                close_price=close_price,
                momentum=None,
                buy_level=None,
                sell_level=None,
            )

        if position is not None:
            favorable_fraction = (
                close_price - position.entry_price
            ) / position.entry_price
            if position.side == PositionSide.SHORT:
                favorable_fraction = -favorable_fraction

            exit_reason = None
            if self.stop_loss_pct > 0 and favorable_fraction <= -self.stop_loss_pct:
                exit_reason = "stop_loss"
            elif (
                self.take_profit_pct > 0 and favorable_fraction >= self.take_profit_pct
            ):
                exit_reason = "take_profit"

            if exit_reason is not None:
                exit_kind = (
                    ActionKind.EXIT_LONG
                    if position.side == PositionSide.LONG
                    else ActionKind.EXIT_SHORT
                )
                decision.actions.append(action(exit_kind, exit_reason, Signal.HOLD))
                return decision

        if direction == 0:
            return decision

        target_side = PositionSide.LONG if direction > 0 else PositionSide.SHORT
        decision.signal = Signal.BUY if direction > 0 else Signal.SELL

        if position is not None:
            if position.side == target_side:
                return decision

            exit_kind = (
                ActionKind.EXIT_LONG
                if position.side == PositionSide.LONG
                else ActionKind.EXIT_SHORT
            )
            reason = "reverse_to_long" if direction > 0 else "reverse_to_short"
            decision.actions.append(action(exit_kind, reason, decision.signal))

        entry_kind = ActionKind.ENTER_LONG if direction > 0 else ActionKind.ENTER_SHORT
        entry_reason = (
            "daily_close_long_regime" if direction > 0 else "daily_close_short_regime"
        )
        decision.actions.append(action(entry_kind, entry_reason, decision.signal))

        return decision
