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

_PRICE_SOURCES = {
    "open": ("open",),
    "high": ("high",),
    "low": ("low",),
    "close": ("close",),
    "hl2": ("high", "low"),
    "hlc3": ("high", "low", "close"),
    "ohlc4": ("open", "high", "low", "close"),
}


@dataclass
class BollingerRsiOversoldStrategy(Strategy):
    """
    Single-entry, long-only adaptation of "Bollinger Band with RSI".

    Enter when RSI is below its oversold threshold and the selected source is
    below its lower Bollinger Band. Exit when RSI exceeds its overbought
    threshold; the exit does not require a Bollinger condition.

    Conditions are states, not crossings. A flat position can enter whenever
    the entry condition holds, including after an earlier protective exit.

    Percentages are fractions: 0.25 means 25%; zero disables protection.
    Defaults preserve the supplied script's 25% stop and 10% target.

    Indicator calculations use price_source. Protective exits and action prices
    use the actual closing price, independent of the selected indicator source.

    prepare() expects chronological, contiguous, closed Binance-style candles.
    Protective exits are close-based and prevent same-candle re-entry.
    Existing short positions are left untouched.
    """

    rsi_length: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    bb_length: int = 20
    bb_mult: float = 2.0
    price_source: str = "close"

    stop_loss_pct: float = 0.25
    take_profit_pct: float = 0.10

    def __post_init__(self) -> None:
        for name in ("rsi_length", "bb_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        for name, minimum, maximum, exclusive_maximum in (
            ("rsi_oversold", 0.0, 100.0, False),
            ("rsi_overbought", 0.0, 100.0, False),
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
                upper_operator = "<" if exclusive_maximum else "<="
                raise ValueError(
                    f"{name} must be finite and satisfy "
                    f"{minimum} <= value {upper_operator} {maximum}"
                )

            setattr(self, name, float(value))

        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")

        if not isinstance(self.price_source, str):
            raise TypeError("price_source must be a string")

        self.price_source = self.price_source.strip().lower()
        if self.price_source not in _PRICE_SOURCES:
            raise ValueError(
                "unsupported price_source; expected one of: "
                + ", ".join(sorted(_PRICE_SOURCES))
            )

    @property
    def name(self) -> str:
        return "bollinger_rsi_oversold"

    def warmup_bars(self) -> int:
        # State conditions need current values only, unlike crossover strategies.
        return max(self.rsi_length, self.bb_length - 1)

    def lookback_bars(self, interval: str) -> int:
        # Reduce recursive RSI initialization effects in rolling live windows.
        return max(
            super().lookback_bars(interval),
            500,
            10 * self.rsi_length + self.bb_length,
        )

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()

        for column in ("source_price", "rsi", "bb_basis", "bb_upper", "bb_lower"):
            df[column] = np.nan
        df["buy_signal"] = False
        df["sell_signal"] = False

        if df.empty:
            return df

        self._validate_candles(df)

        source_columns = list(_PRICE_SOURCES[self.price_source])
        source = df.loc[:, source_columns].astype(float).mean(axis=1)

        rsi = wilder_rsi(source, self.rsi_length)
        basis = source.rolling(self.bb_length).mean()
        deviation = source.rolling(self.bb_length).std(ddof=0) * self.bb_mult
        lower = basis - deviation

        df["source_price"] = source
        df["rsi"] = rsi
        df["bb_basis"] = basis
        df["bb_upper"] = basis + deviation
        df["bb_lower"] = lower

        df["buy_signal"] = (rsi < self.rsi_oversold) & (source < lower)
        df["sell_signal"] = rsi > self.rsi_overbought

        return df

    def _validate_candles(self, df: pd.DataFrame) -> None:
        price_columns = {"close", *_PRICE_SOURCES[self.price_source]}
        required = {"open_time", "close_time"} | price_columns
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

        for column in sorted(price_columns):
            values = df[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{column} must contain positive finite prices")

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
            if position.side != PositionSide.LONG:
                return decision

            favorable_fraction = (
                close_price - position.entry_price
            ) / position.entry_price

            exit_reason = None
            if self.stop_loss_pct > 0 and favorable_fraction <= -self.stop_loss_pct:
                exit_reason = "stop_loss"
            elif (
                self.take_profit_pct > 0 and favorable_fraction >= self.take_profit_pct
            ):
                exit_reason = "take_profit"

            if exit_reason is not None:
                decision.actions.append(
                    action(ActionKind.EXIT_LONG, exit_reason, Signal.HOLD)
                )
                return decision

        if bool(row["sell_signal"]):
            decision.signal = Signal.SELL

            if position is not None:
                decision.actions.append(
                    action(ActionKind.EXIT_LONG, "rsi_overbought", Signal.SELL)
                )

        elif bool(row["buy_signal"]):
            decision.signal = Signal.BUY

            if position is None:
                decision.actions.append(
                    action(
                        ActionKind.ENTER_LONG,
                        "rsi_bollinger_oversold",
                        Signal.BUY,
                    )
                )

        return decision
