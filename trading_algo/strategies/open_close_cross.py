from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, isfinite, sqrt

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

_DAY_MS = 86_400_000

_MA_TYPES = frozenset(
    {
        "SMA",
        "EMA",
        "DEMA",
        "TEMA",
        "WMA",
        "VWMA",
        "SMMA",
        "HULLMA",
        "LSMA",
        "ALMA",
        "SSMA",
        "TMA",
    }
)

_RECURSIVE_MA_TYPES = frozenset({"EMA", "DEMA", "TEMA", "SMMA", "SSMA"})


@dataclass
class OpenCloseCrossStrategy(Strategy):
    """
    Confirmed-candle Open/Close Cross strategy.

    prepare() expects chronological, contiguous, closed Binance-style candles.
    Alternate candles are aggregated before calculating their moving averages.
    An alternate value becomes visible at its closing constituent candle.

    Stops and targets are evaluated against candle closes. They are not resting
    orders and do not provide intrabar protection.

    Recursive averages depend on the supplied history's initial state. The
    settling period reduces startup effects but does not guarantee identical
    values when prepare() receives different historical windows.
    """

    use_alternate_resolution: bool = True
    resolution_multiplier: int = 3
    basis_type: str = "SMMA"
    basis_length: int = 8
    offset_sigma: int = 6
    offset_alma: float = 0.85
    delay_offset: int = 0
    trade_type: str = "BOTH"

    stop_loss_ticks: int = 0
    take_profit_ticks: int = 0
    tick_size: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.use_alternate_resolution, bool):
            raise TypeError("use_alternate_resolution must be a boolean")

        for name, minimum in (
            ("resolution_multiplier", 1),
            ("basis_length", 1),
            ("offset_sigma", 0),
            ("delay_offset", 0),
            ("stop_loss_ticks", 0),
            ("take_profit_ticks", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        if not isinstance(self.basis_type, str):
            raise TypeError("basis_type must be a string")
        self.basis_type = self.basis_type.strip().upper()
        if self.basis_type not in _MA_TYPES:
            raise ValueError(
                f"unsupported basis_type; expected one of: {', '.join(sorted(_MA_TYPES))}"
            )

        if not isinstance(self.trade_type, str):
            raise TypeError("trade_type must be a string")
        self.trade_type = self.trade_type.strip().upper()
        if self.trade_type not in {"LONG", "SHORT", "BOTH", "NONE"}:
            raise ValueError("trade_type must be LONG, SHORT, BOTH, or NONE")

        if (
            isinstance(self.offset_alma, bool)
            or not isinstance(self.offset_alma, (int, float))
            or not isfinite(self.offset_alma)
            or not 0.0 <= self.offset_alma <= 1.0
        ):
            raise ValueError("offset_alma must be a finite number between 0 and 1")

        if self.basis_type == "ALMA" and self.offset_sigma == 0:
            raise ValueError("ALMA requires offset_sigma > 0")

        if self.tick_size is not None and (
            isinstance(self.tick_size, bool)
            or not isinstance(self.tick_size, (int, float))
            or not isfinite(self.tick_size)
            or self.tick_size <= 0
        ):
            raise ValueError("tick_size must be positive and finite")

        if (self.stop_loss_ticks or self.take_profit_ticks) and self.tick_size is None:
            raise ValueError(
                "tick_size is required when stop_loss_ticks or take_profit_ticks "
                "is enabled"
            )

    @property
    def name(self) -> str:
        return "open_close_cross"

    def _settling_bars(self) -> int:
        if self.basis_type in _RECURSIVE_MA_TYPES:
            return 10 * self.basis_length
        if self.basis_type == "TMA":
            return 2 * self.basis_length - 1
        if self.basis_type == "HULLMA":
            return self.basis_length + self._hull_root_length() - 1
        return self.basis_length

    def warmup_bars(self) -> int:
        multiplier = self.resolution_multiplier if self.use_alternate_resolution else 1
        # Allow for a partial first alternate candle and a previous crossover value.
        return multiplier * (self._settling_bars() + self.delay_offset + 2)

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()
        df["occ_open_ma"] = np.nan
        df["occ_close_ma"] = np.nan
        df["occ_ready"] = False
        df["buy_signal"] = False
        df["sell_signal"] = False

        if df.empty:
            return df

        base_ms = self._validate_candles(df)
        multiplier = self.resolution_multiplier if self.use_alternate_resolution else 1

        if multiplier == 1:
            context = df.reset_index(drop=True)
        else:
            context = self._aggregate_complete_candles(df, base_ms, multiplier)

        if context.empty:
            return df

        open_ma = self._moving_average(
            context["open"].shift(self.delay_offset),
            context["volume"],
        )
        close_ma = self._moving_average(
            context["close"].shift(self.delay_offset),
            context["volume"],
        )

        ready = np.arange(len(context)) >= self._settling_bars() + self.delay_offset - 1
        ready &= open_ma.notna().to_numpy() & close_ma.notna().to_numpy()

        # Each value is available at its own close, never at its opening time.
        available_at = context["close_time"].to_numpy(dtype=np.int64)
        observed_at = df["close_time"].to_numpy(dtype=np.int64)
        context_indices = np.searchsorted(available_at, observed_at, side="right") - 1

        has_context = context_indices >= 0
        aligned_open = np.full(len(df), np.nan)
        aligned_close = np.full(len(df), np.nan)
        aligned_ready = np.zeros(len(df), dtype=bool)

        selected_indices = context_indices[has_context]
        aligned_open[has_context] = open_ma.to_numpy()[selected_indices]
        aligned_close[has_context] = close_ma.to_numpy()[selected_indices]
        aligned_ready[has_context] = ready[selected_indices]

        df["occ_open_ma"] = aligned_open
        df["occ_close_ma"] = aligned_close
        df["occ_ready"] = aligned_ready

        previous_open = df["occ_open_ma"].shift(1)
        previous_close = df["occ_close_ma"].shift(1)

        # Equality on the previous candle counts as a valid crossover boundary.
        df["buy_signal"] = (
            df["occ_ready"]
            & (df["occ_close_ma"] > df["occ_open_ma"])
            & (previous_close <= previous_open)
        )
        df["sell_signal"] = (
            df["occ_ready"]
            & (df["occ_close_ma"] < df["occ_open_ma"])
            & (previous_close >= previous_open)
        )

        return df

    def _validate_candles(self, df: pd.DataFrame) -> int:
        required = {
            "open_time",
            "close_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
        }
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

        for column in ("open", "high", "low", "close", "volume"):
            values = df[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{column} must contain finite numbers")
            if column == "volume":
                if (values < 0).any():
                    raise ValueError("volume must be non-negative")
            elif (values <= 0).any():
                raise ValueError(f"{column} must contain positive prices")

        open_times = df["open_time"].to_numpy(dtype=np.int64)
        close_times = df["close_time"].to_numpy(dtype=np.int64)

        # Binance close_time is the last millisecond inside the candle.
        durations = close_times - open_times + 1
        base_ms = int(durations[0])
        if base_ms <= 0 or not np.equal(durations, base_ms).all():
            raise ValueError("candles must have a uniform positive duration")

        if len(df) > 1 and not np.equal(np.diff(open_times), base_ms).all():
            raise ValueError(
                "candles must be chronological, unique, and contiguous; "
                "repair missing candles before preparing the strategy"
            )

        return base_ms

    @staticmethod
    def _aggregate_complete_candles(
        df: pd.DataFrame,
        base_ms: int,
        multiplier: int,
    ) -> pd.DataFrame:
        selected_ms = base_ms * multiplier
        if selected_ms > _DAY_MS or _DAY_MS % selected_ms:
            raise ValueError(
                "alternate resolution must be an intraday UTC-aligned period "
                "that divides 24 hours; calendar/multi-day aggregation is unsupported"
            )

        open_times = df["open_time"].to_numpy(dtype=np.int64)
        if (open_times % base_ms != 0).any():
            raise ValueError("alternate aggregation requires UTC-aligned base candles")

        work = df.copy()
        work["_occ_bucket"] = (open_times // selected_ms) * selected_ms

        grouped = work.groupby("_occ_bucket", sort=True)
        context = grouped.agg(
            open_time=("open_time", "first"),
            close_time=("close_time", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            constituent_count=("open_time", "size"),
        )

        bucket_open = context.index.to_numpy(dtype=np.int64)
        complete = (
            (context["constituent_count"].to_numpy() == multiplier)
            & (context["open_time"].to_numpy() == bucket_open)
            & (context["close_time"].to_numpy() == bucket_open + selected_ms - 1)
        )

        # Discard incomplete first/last buckets rather than treating them as candles.
        return (
            context.loc[complete]
            .drop(columns="constituent_count")
            .reset_index(drop=True)
        )

    def _hull_root_length(self) -> int:
        return max(1, int(sqrt(self.basis_length) + 0.5))

    @staticmethod
    def _wma(source: pd.Series, length: int) -> pd.Series:
        weights = np.arange(1, length + 1, dtype=float)
        return source.rolling(length).apply(
            lambda window: float(np.dot(window, weights) / weights.sum()),
            raw=True,
        )

    def _moving_average(
        self,
        source: pd.Series,
        volume: pd.Series,
    ) -> pd.Series:
        length = self.basis_length
        kind = self.basis_type

        if kind == "SMA":
            return source.rolling(length).mean()

        if kind in {"EMA", "DEMA", "TEMA"}:
            ema1 = source.ewm(span=length, adjust=False).mean()
            if kind == "EMA":
                return ema1
            ema2 = ema1.ewm(span=length, adjust=False).mean()
            if kind == "DEMA":
                return 2.0 * ema1 - ema2
            ema3 = ema2.ewm(span=length, adjust=False).mean()
            return 3.0 * (ema1 - ema2) + ema3

        if kind == "WMA":
            return self._wma(source, length)

        if kind == "VWMA":
            denominator = volume.rolling(length).sum()
            numerator = (source * volume).rolling(length).sum()
            return numerator / denominator.where(denominator > 0)

        if kind == "SMMA":
            seeds = source.rolling(length).mean().to_numpy()
            values = source.to_numpy(dtype=float)
            smoothed = np.full(len(source), np.nan)
            previous = np.nan

            for i, value in enumerate(values):
                if np.isnan(value):
                    previous = np.nan
                elif np.isnan(previous):
                    previous = seeds[i]
                else:
                    previous = (previous * (length - 1) + value) / length
                smoothed[i] = previous

            return pd.Series(smoothed, index=source.index)

        if kind == "HULLMA":
            half_length = max(1, length // 2)
            intermediate = 2.0 * self._wma(source, half_length) - self._wma(
                source, length
            )
            return self._wma(intermediate, self._hull_root_length())

        if kind == "LSMA":
            if length == 1:
                return source.copy()

            x = np.arange(length, dtype=float)
            centered_x = x - x.mean()
            denominator = float(np.dot(centered_x, centered_x))
            evaluation_x = length - 1 - self.offset_sigma

            def regress(window: np.ndarray) -> float:
                mean = float(window.mean())
                slope = float(np.dot(centered_x, window - mean) / denominator)
                return mean + slope * (evaluation_x - x.mean())

            return source.rolling(length).apply(regress, raw=True)

        if kind == "ALMA":
            center = self.offset_alma * (length - 1)
            width = length / self.offset_sigma
            distances = (np.arange(length, dtype=float) - center) / width
            log_weights = -0.5 * distances**2
            # Normalizing in log space avoids all weights underflowing to zero.
            weights = np.exp(log_weights - log_weights.max())
            weights /= weights.sum()
            return source.rolling(length).apply(
                lambda window: float(np.dot(window, weights)),
                raw=True,
            )

        if kind == "TMA":
            return source.rolling(length).mean().rolling(length).mean()

        # Keep the original script's constants and zero-initialized recurrence.
        a1 = exp(-1.414 * 3.14159 / length)
        c2 = 2.0 * a1 * cos(1.414 * 3.14159 / length)
        c3 = -(a1 * a1)
        c1 = 1.0 - c2 - c3

        values = source.to_numpy(dtype=float)
        filtered = np.full(len(source), np.nan)

        for i, value in enumerate(values):
            if np.isnan(value):
                continue

            previous_source = (
                values[i - 1] if i > 0 and not np.isnan(values[i - 1]) else 0.0
            )
            previous_filter = (
                filtered[i - 1] if i > 0 and not np.isnan(filtered[i - 1]) else 0.0
            )
            older_filter = (
                filtered[i - 2] if i > 1 and not np.isnan(filtered[i - 2]) else 0.0
            )

            filtered[i] = (
                c1 * (value + previous_source) / 2.0
                + c2 * previous_filter
                + c3 * older_filter
            )

        return pd.Series(filtered, index=source.index)

    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        row = prepared.iloc[idx]
        timestamp = int(row["close_time"])
        close_price = float(row["close"])
        actions: list[StrategyAction] = []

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

        signal = Signal.HOLD

        if self.trade_type != "NONE":
            # Risk exits remain available while the averages are warming up.
            exit_reason = self._risk_exit_reason(position, close_price)
            if exit_reason is not None and position is not None:
                exit_kind = (
                    ActionKind.EXIT_LONG
                    if position.side == PositionSide.LONG
                    else ActionKind.EXIT_SHORT
                )
                actions.append(action(exit_kind, exit_reason, Signal.HOLD))

                # A protective exit wins over a crossover on the same candle.
                return StrategyDecision(
                    signal=Signal.HOLD,
                    actions=actions,
                    momentum=None,
                    buy_level=None,
                    sell_level=None,
                )

            if bool(row["occ_ready"]):
                remaining_side = position.side if position is not None else None

                if bool(row["buy_signal"]):
                    signal = Signal.BUY

                    if remaining_side == PositionSide.SHORT:
                        reason = (
                            "reverse_to_long"
                            if self.trade_type in {"LONG", "BOTH"}
                            else "opposite_signal"
                        )
                        actions.append(action(ActionKind.EXIT_SHORT, reason, signal))
                        remaining_side = None

                    if remaining_side is None and self.trade_type in {"LONG", "BOTH"}:
                        actions.append(
                            action(ActionKind.ENTER_LONG, "open_close_cross_up", signal)
                        )

                elif bool(row["sell_signal"]):
                    signal = Signal.SELL

                    if remaining_side == PositionSide.LONG:
                        reason = (
                            "reverse_to_short"
                            if self.trade_type in {"SHORT", "BOTH"}
                            else "opposite_signal"
                        )
                        actions.append(action(ActionKind.EXIT_LONG, reason, signal))
                        remaining_side = None

                    if remaining_side is None and self.trade_type in {"SHORT", "BOTH"}:
                        actions.append(
                            action(
                                ActionKind.ENTER_SHORT,
                                "open_close_cross_down",
                                signal,
                            )
                        )

        return StrategyDecision(
            signal=signal,
            actions=actions,
            momentum=None,
            buy_level=None,
            sell_level=None,
        )

    def _risk_exit_reason(
        self,
        position: Position | None,
        close_price: float,
    ) -> str | None:
        if position is None or self.tick_size is None:
            return None

        direction = 1.0 if position.side == PositionSide.LONG else -1.0
        favorable_distance = direction * (close_price - position.entry_price)

        if (
            self.stop_loss_ticks > 0
            and favorable_distance <= -self.stop_loss_ticks * self.tick_size
        ):
            return "stop_loss"

        if (
            self.take_profit_ticks > 0
            and favorable_distance >= self.take_profit_ticks * self.tick_size
        ):
            return "take_profit"

        return None
