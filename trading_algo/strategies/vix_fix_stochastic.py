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


@dataclass
class VixFixStochasticStrategy(Strategy):
    """
    Single-entry adaptation of the supplied Vix FIX / StochRSI strategy.

    Despite the original title, exits use price stochastic, not StochRSI.
    Entries use filtered or aggressive Williams Vix Fix conditions. Bollinger
    Bands are calculated on WVF, not on closing prices.

    No pyramiding or short entries. An existing short position is untouched.

    Percentages are fractions: 0.02 means 2%; zero disables protection.
    Protective exits use closing prices and suppress same-candle re-entry.

    prepare() requires chronological, contiguous, closed Binance-style candles.
    Full indicator/lookback history is required before trading, so startup
    signals can differ from the original's handling of incomplete history.
    """

    stoch_length: int = 14
    stoch_overbought: float = 80.0
    smooth_k: int = 3
    smooth_d: int = 3

    wvf_length: int = 22
    bb_length: int = 20
    bb_mult: float = 2.0
    range_length: int = 50
    range_high_fraction: float = 0.85

    long_term_lookback: int = 40
    medium_term_lookback: int = 14
    price_strength: int = 3

    stop_loss_pct: float = 0.0
    take_profit_pct: float = 0.0

    def __post_init__(self) -> None:
        for name, minimum, maximum in (
            ("stoch_length", 1, None),
            ("smooth_k", 1, None),
            ("smooth_d", 1, None),
            ("wvf_length", 1, None),
            ("bb_length", 1, None),
            ("range_length", 1, None),
            ("long_term_lookback", 25, 99),
            ("medium_term_lookback", 10, 20),
            ("price_strength", 1, 9),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
                or (maximum is not None and value > maximum)
            ):
                upper = f" and <= {maximum}" if maximum is not None else ""
                raise ValueError(f"{name} must be an integer >= {minimum}{upper}")

        for name, minimum, maximum, exclusive_minimum, exclusive_maximum in (
            ("stoch_overbought", 0.0, 100.0, False, False),
            ("bb_mult", 1.0, 5.0, False, False),
            ("range_high_fraction", 0.0, 1.0, True, False),
            ("stop_loss_pct", 0.0, 1.0, False, True),
            ("take_profit_pct", 0.0, 1.0, False, True),
        ):
            value = getattr(self, name)
            invalid = (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            )

            if not invalid:
                below_minimum = (
                    value <= minimum if exclusive_minimum else value < minimum
                )
                above_maximum = (
                    value >= maximum if exclusive_maximum else value > maximum
                )
                invalid = below_minimum or above_maximum

            if invalid:
                lower_operator = "<" if exclusive_minimum else "<="
                upper_operator = "<" if exclusive_maximum else "<="
                raise ValueError(
                    f"{name} must be finite and satisfy "
                    f"{minimum} {lower_operator} value "
                    f"{upper_operator} {maximum}"
                )

            setattr(self, name, float(value))

    @property
    def name(self) -> str:
        return "vix_fix_stochastic"

    def warmup_bars(self) -> int:
        # WVF thresholds and the stochastic crossing require previous values.
        wvf_warmup = self.wvf_length + max(self.bb_length, self.range_length) - 1
        stochastic_warmup = self.stoch_length + self.smooth_k + self.smooth_d - 2

        return max(
            wvf_warmup,
            stochastic_warmup,
            self.long_term_lookback,
            self.medium_term_lookback,
            self.price_strength,
            1,
        )

    @staticmethod
    def _sma_available(source: pd.Series, length: int) -> pd.Series:
        """
        Average the latest `length` available observations.

        Undefined stochastic values are not converted to zero. Once an average
        exists, missing observations retain it until another value arrives.
        """
        positional = pd.Series(source.to_numpy(dtype=float))
        available = positional.dropna()
        averaged = available.rolling(length).mean()
        aligned = averaged.reindex(positional.index).ffill()

        return pd.Series(aligned.to_numpy(), index=source.index)

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()

        for column in (
            "stoch_raw",
            "stoch_k",
            "stoch_d",
            "wvf",
            "wvf_midline",
            "wvf_upper_band",
            "wvf_lower_band",
            "wvf_range_high",
        ):
            df[column] = np.nan

        for column in (
            "vix_ready",
            "wvf_extreme",
            "wvf_recovered",
            "wvf_still_elevated",
            "stoch_cross_up",
            "filtered_entry",
            "aggressive_entry",
            "buy_signal",
            "sell_signal",
        ):
            df[column] = False

        if df.empty:
            return df

        self._validate_candles(df)

        open_ = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        highest_high = high.rolling(self.stoch_length).max()
        lowest_low = low.rolling(self.stoch_length).min()
        stochastic_range = highest_high - lowest_low

        raw_stochastic = (
            100.0 * (close - lowest_low) / stochastic_range.where(stochastic_range > 0)
        )
        k = self._sma_available(raw_stochastic, self.smooth_k)
        d = self._sma_available(k, self.smooth_d)

        highest_close = close.rolling(self.wvf_length).max()
        wvf = 100.0 * (highest_close - low) / highest_close

        midline = wvf.rolling(self.bb_length).mean()
        deviation = wvf.rolling(self.bb_length).std(ddof=0) * self.bb_mult
        upper_band = midline + deviation
        lower_band = midline - deviation

        # This scales a rolling maximum; it is not a statistical quantile.
        range_high = wvf.rolling(self.range_length).max() * self.range_high_fraction

        extreme = (wvf >= upper_band) | (wvf >= range_high)
        previous_extreme = (wvf.shift(1) >= upper_band.shift(1)) | (
            wvf.shift(1) >= range_high.shift(1)
        )
        below_both = (wvf < upper_band) & (wvf < range_high)

        recovered = previous_extreme & below_both
        still_elevated = previous_extreme & ~below_both

        up_range = (low > low.shift(1)) & (close > high.shift(1))
        aggressive_up_range = (close > close.shift(1)) & (close > open_.shift(1))

        price_strength = close > close.shift(self.price_strength)
        below_prior_price = (close < close.shift(self.long_term_lookback)) | (
            close < close.shift(self.medium_term_lookback)
        )

        ready = pd.Series(
            np.arange(len(df)) >= self.warmup_bars(),
            index=df.index,
        )

        filtered_entry = (
            ready & up_range & price_strength & below_prior_price & recovered
        )
        aggressive_entry = (
            ready
            & aggressive_up_range
            & price_strength
            & below_prior_price
            & still_elevated
        )

        stochastic_cross_up = (k > d) & (k.shift(1) <= d.shift(1))

        df["stoch_raw"] = raw_stochastic
        df["stoch_k"] = k
        df["stoch_d"] = d
        df["wvf"] = wvf
        df["wvf_midline"] = midline
        df["wvf_upper_band"] = upper_band
        df["wvf_lower_band"] = lower_band
        df["wvf_range_high"] = range_high

        df["vix_ready"] = ready
        df["wvf_extreme"] = extreme
        df["wvf_recovered"] = recovered
        df["wvf_still_elevated"] = still_elevated
        df["stoch_cross_up"] = stochastic_cross_up
        df["filtered_entry"] = filtered_entry
        df["aggressive_entry"] = aggressive_entry
        df["buy_signal"] = filtered_entry | aggressive_entry
        df["sell_signal"] = ready & stochastic_cross_up & (k > self.stoch_overbought)

        return df

    @staticmethod
    def _validate_candles(df: pd.DataFrame) -> None:
        required = {"open_time", "close_time", "open", "high", "low", "close"}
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

        prices = {}
        for column in ("open", "high", "low", "close"):
            values = df[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{column} must contain positive finite prices")
            prices[column] = values

        if (
            (prices["high"] < np.maximum(prices["open"], prices["close"]))
            | (prices["low"] > np.minimum(prices["open"], prices["close"]))
            | (prices["high"] < prices["low"])
        ).any():
            raise ValueError(
                "candle high/low must contain the opening and closing prices"
            )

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
                decision.actions.append(
                    action(
                        ActionKind.EXIT_LONG,
                        "stochastic_overbought_cross_up",
                        Signal.SELL,
                    )
                )
            elif bool(row["buy_signal"]):
                # Preserve the signal without adding another entry.
                decision.signal = Signal.BUY

            return decision

        if bool(row["buy_signal"]):
            decision.signal = Signal.BUY
            reason = (
                "wvf_filtered_entry"
                if bool(row["filtered_entry"])
                else "wvf_aggressive_entry"
            )
            decision.actions.append(action(ActionKind.ENTER_LONG, reason, Signal.BUY))
        elif bool(row["sell_signal"]):
            decision.signal = Signal.SELL

        return decision
