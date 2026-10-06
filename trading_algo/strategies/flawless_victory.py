# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Translated from "Flawless Victory Strategy", © Bunghole.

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
from .base import Strategy

_RSI_LENGTH = 14
_MFI_LENGTH = 14

_BB_LENGTHS = {
    1: 20,
    2: 17,
    3: 20,
}

_DEFAULT_RISK = {
    1: (0.0, 0.0),
    2: (0.06604, 0.02328),
    3: (0.08882, 0.02317),
}


@dataclass
class FlawlessVictoryStrategy(Strategy):
    """
    Long-only Flawless Victory strategy with one selected rule version.

    None selects the source script's version-specific protective defaults.
    Zero explicitly disables a stop or target. Values are fractions:
    stop_loss_pct=0.02 means 2%.

    prepare() expects chronological, contiguous, closed Binance-style candles.
    RSI uses SMA-seeded Wilder smoothing. Version 3 preserves the supplied
    Pine function's literal MFI behavior, including undefined values when
    negative money flow is zero.

    Protective exits are evaluated against candle closes, not intrabar prices.
    A protective exit suppresses same-candle re-entry.

    Existing short positions are left untouched: this strategy does not manage
    or reverse them. Sizing, fees, leverage, and execution remain broker concerns.
    """

    version: int = 1
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version not in _BB_LENGTHS
        ):
            raise ValueError("version must be 1, 2, or 3")

        default_stop, default_target = _DEFAULT_RISK[self.version]

        for name, default in (
            ("stop_loss_pct", default_stop),
            ("take_profit_pct", default_target),
        ):
            value = getattr(self, name)
            if value is None:
                value = default

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0.0 <= value < 1.0
            ):
                raise ValueError(
                    f"{name} must be a finite fraction between 0 and 1 "
                    "(exclusive of 1); use 0.02 for 2%"
                )

            setattr(self, name, float(value))

    @property
    def name(self) -> str:
        return f"flawless_victory_v{self.version}"

    def warmup_bars(self) -> int:
        # RSI first becomes available at index 14; the BB window is longer.
        return _BB_LENGTHS[self.version] - 1

    def lookback_bars(self, interval: str) -> int:
        # Extra history reduces recursive RSI initialization differences between
        # rolling live windows and a full-history backtest.
        return max(super().lookback_bars(interval), 500)

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()

        for column in ("rsi", "mfi", "bb_basis", "bb_upper", "bb_lower"):
            df[column] = np.nan
        df["buy_signal"] = False
        df["sell_signal"] = False

        if df.empty:
            return df

        self._validate_candles(df)
        close = df["close"].astype(float)

        change = close.diff()
        average_gain = self._rma(change.clip(lower=0), _RSI_LENGTH)
        average_loss = self._rma((-change).clip(lower=0), _RSI_LENGTH)

        ratio = average_gain / average_loss.where(average_loss != 0)
        calculated_rsi = 100.0 - 100.0 / (1.0 + ratio)

        # Preserve the script's precedence: both zero -> RSI 100.
        df["rsi"] = np.select(
            [
                average_loss.to_numpy() == 0,
                average_gain.to_numpy() == 0,
            ],
            [100.0, 0.0],
            default=calculated_rsi.to_numpy(),
        )

        bb_length = _BB_LENGTHS[self.version]
        basis = close.rolling(bb_length).mean()
        deviation = close.rolling(bb_length).std(ddof=0)

        df["bb_basis"] = basis
        df["bb_upper"] = basis + deviation
        df["bb_lower"] = basis - deviation

        below_band = close < df["bb_lower"]
        above_band = close > df["bb_upper"]

        if self.version == 1:
            df["buy_signal"] = below_band & (df["rsi"] > 42)
            df["sell_signal"] = above_band & (df["rsi"] > 70)

        elif self.version == 2:
            df["buy_signal"] = below_band & (df["rsi"] > 42)
            df["sell_signal"] = above_band & (df["rsi"] > 76)

        else:
            df["mfi"] = self._pine_mfi(df)
            df["buy_signal"] = below_band & (df["mfi"] < 60)
            df["sell_signal"] = above_band & (df["rsi"] > 65) & (df["mfi"] > 64)

        return df

    def _validate_candles(self, df: pd.DataFrame) -> None:
        required = {"open_time", "close_time", "close"}
        if self.version == 3:
            required |= {"high", "low", "volume"}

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

        price_columns = ("high", "low", "close") if self.version == 3 else ("close",)
        for column in price_columns:
            values = df[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{column} must contain positive finite prices")

        if self.version == 3:
            volume = df["volume"].to_numpy(dtype=float)
            if not np.isfinite(volume).all() or (volume < 0).any():
                raise ValueError("volume must contain finite non-negative values")

            high = df["high"].to_numpy(dtype=float)
            low = df["low"].to_numpy(dtype=float)
            close = df["close"].to_numpy(dtype=float)
            if ((high < close) | (low > close) | (high < low)).any():
                raise ValueError("candle high/low must contain the closing price")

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

    @staticmethod
    def _rma(source: pd.Series, length: int) -> pd.Series:
        seeds = source.rolling(length).mean().to_numpy(dtype=float)
        values = source.to_numpy(dtype=float)
        smoothed = np.full(len(source), np.nan)
        previous = np.nan
        alpha = 1.0 / length

        for i, value in enumerate(values):
            if np.isnan(value):
                previous = np.nan
                continue

            if np.isnan(previous):
                previous = seeds[i]
            else:
                previous = alpha * value + (1.0 - alpha) * previous

            smoothed[i] = previous

        return pd.Series(smoothed, index=source.index)

    @staticmethod
    def _pine_mfi(df: pd.DataFrame) -> pd.Series:
        typical_price = (
            df["high"].astype(float)
            + df["low"].astype(float)
            + df["close"].astype(float)
        ) / 3.0
        change = typical_price.diff()
        money_flow = df["volume"].astype(float) * typical_price

        # On the first bar, change is unavailable. Pine's ternary selects the
        # else branch, so the initial money flow appears in both sums.
        positive_flow = money_flow.where(~change.le(0), 0.0)
        negative_flow = money_flow.where(~change.ge(0), 0.0)

        upper = positive_flow.rolling(_MFI_LENGTH).sum()
        lower = negative_flow.rolling(_MFI_LENGTH).sum()

        # The source helper returns its final expression, not its preceding
        # standalone if expressions. Mask zero division instead of correcting
        # the original into a conventional MFI implementation.
        ratio = upper / lower.where(lower != 0)
        return 100.0 - 100.0 / (1.0 + ratio)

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
            stop_loss = self.stop_loss_pct or 0.0
            take_profit = self.take_profit_pct or 0.0

            exit_reason = None
            if stop_loss > 0 and favorable_fraction <= -stop_loss:
                exit_reason = "stop_loss"
            elif take_profit > 0 and favorable_fraction >= take_profit:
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
                    action(
                        ActionKind.EXIT_LONG,
                        f"v{self.version}_sell_signal",
                        Signal.SELL,
                    )
                )

        elif bool(row["buy_signal"]):
            decision.signal = Signal.BUY

            if position is None:
                decision.actions.append(
                    action(
                        ActionKind.ENTER_LONG,
                        f"v{self.version}_buy_signal",
                        Signal.BUY,
                    )
                )

        return decision
