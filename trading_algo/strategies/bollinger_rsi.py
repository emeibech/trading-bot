from __future__ import annotations

from dataclasses import dataclass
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
from ..utils import wilder_rsi
from .base import Strategy


@dataclass
class BollingerRsiStrategy(Strategy):
    """
    ChartArt's Bollinger + RSI Double Strategy.

    Long entries require simultaneous RSI and lower-band upward crossings.
    Short entries require simultaneous RSI and upper-band downward crossings.
    Opposite signals reverse positions; same-side signals do not pyramid.

    rsi_value sets the lower threshold; the upper threshold is 100 - rsi_value.
    Protective percentages are fractions: 0.02 means 2%; zero disables them.

    prepare() expects chronological, contiguous, closed Binance-style candles.
    Pine's already-triggered entry stops are represented as immediate strategy
    actions. Order placement/fills remain the execution layer's responsibility.

    Protective exits use closing prices, not intrabar prices, and suppress
    same-candle re-entry.
    """

    rsi_length: int = 16
    rsi_value: float = 45.0
    bb_length: int = 20
    bb_mult: float = 2.0
    stop_loss_pct: float = 0.0
    take_profit_pct: float = 0.0

    def __post_init__(self) -> None:
        for name in ("rsi_length", "bb_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        for name, minimum, maximum, exclusive_maximum in (
            ("rsi_value", 0.0, 100.0, False),
            ("bb_mult", 0.001, 50.0, False),
            ("stop_loss_pct", 0.0, 1.0, True),
            ("take_profit_pct", 0.0, 1.0, True),
        ):
            value = getattr(self, name)
            invalid = (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            )
            if not invalid:
                invalid = value < minimum or (
                    value >= maximum if exclusive_maximum else value > maximum
                )

            if invalid:
                upper_bound = "<" if exclusive_maximum else "<="
                raise ValueError(
                    f"{name} must be finite and satisfy "
                    f"{minimum} <= value {upper_bound} {maximum}"
                )

            setattr(self, name, float(value))

    @property
    def name(self) -> str:
        return "bollinger_rsi"

    def warmup_bars(self) -> int:
        # Crossings require both current and previous indicator values.
        return max(self.rsi_length + 1, self.bb_length)

    def lookback_bars(self, interval: str) -> int:
        # Reduce recursive RSI initialization effects in rolling live windows.
        return max(
            super().lookback_bars(interval),
            500,
            10 * self.rsi_length + self.bb_length + 2,
        )

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()

        for column in ("rsi", "bb_basis", "bb_upper", "bb_lower"):
            df[column] = np.nan

        for column in (
            "rsi_cross_up",
            "rsi_cross_down",
            "price_cross_up",
            "price_cross_down",
            "buy_signal",
            "sell_signal",
        ):
            df[column] = False

        if df.empty:
            return df

        self._validate_candles(df)
        close = df["close"].astype(float)
        rsi = wilder_rsi(close, self.rsi_length)

        basis = close.rolling(self.bb_length).mean()
        deviation = close.rolling(self.bb_length).std(ddof=0) * self.bb_mult
        upper = basis + deviation
        lower = basis - deviation

        previous_close = close.shift(1)
        previous_rsi = rsi.shift(1)
        oversold = self.rsi_value
        overbought = 100.0 - self.rsi_value

        df["rsi"] = rsi
        df["bb_basis"] = basis
        df["bb_upper"] = upper
        df["bb_lower"] = lower

        df["rsi_cross_up"] = (rsi > oversold) & (previous_rsi <= oversold)
        df["rsi_cross_down"] = (rsi < overbought) & (previous_rsi >= overbought)

        # Compare each price against the band from the same candle. Using the
        # current band for both comparisons changes dynamic-band crossings.
        df["price_cross_up"] = (close > lower) & (previous_close <= lower.shift(1))
        df["price_cross_down"] = (close < upper) & (previous_close >= upper.shift(1))

        df["buy_signal"] = df["rsi_cross_up"] & df["price_cross_up"]
        df["sell_signal"] = df["rsi_cross_down"] & df["price_cross_down"]

        return df

    @staticmethod
    def _validate_candles(df: pd.DataFrame) -> None:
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

        close = df["close"].to_numpy(dtype=float)
        if not np.isfinite(close).all() or (close <= 0).any():
            raise ValueError("close must contain positive finite prices")

        open_times = df["open_time"].to_numpy(dtype=np.int64)
        close_times = df["close_time"].to_numpy(dtype=np.int64)
        durations = close_times - open_times + 1
        base_ms = int(durations[0])

        if base_ms <= 0 or not np.equal(durations, base_ms).all():
            raise ValueError("candles must have a uniform positive duration")

        if len(df) > 1 and not np.equal(np.diff(open_times), base_ms).all():
            raise ValueError(
                "candles must be chronological, unique, and contiguous; "
                "repair missing candles before preparing the strategy"
            )

    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        row = prepared.iloc[idx]
        timestamp = int(row["close_time"])
        close_price = float(row["close"])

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

        if bool(row["buy_signal"]):
            decision.signal = Signal.BUY

            if position is not None and position.side == PositionSide.LONG:
                return decision

            if position is not None:
                decision.actions.append(
                    action(ActionKind.EXIT_SHORT, "reverse_to_long", Signal.BUY)
                )

            decision.actions.append(
                action(ActionKind.ENTER_LONG, "rsi_bb_buy_signal", Signal.BUY)
            )

        elif bool(row["sell_signal"]):
            decision.signal = Signal.SELL

            if position is not None and position.side == PositionSide.SHORT:
                return decision

            if position is not None:
                decision.actions.append(
                    action(ActionKind.EXIT_LONG, "reverse_to_short", Signal.SELL)
                )

            decision.actions.append(
                action(ActionKind.ENTER_SHORT, "rsi_bb_sell_signal", Signal.SELL)
            )

        return decision
