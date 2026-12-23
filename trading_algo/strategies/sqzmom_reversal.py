from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any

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
from ..utils import interval_to_ms, rolling_linreg_last, safe_float, true_range
from .base import Strategy

_DAY_MS = 86_400_000
_VOLUME_MODES = frozenset({"off", "filter", "reverse"})


@dataclass
class SqzMomReversalStrategy(Strategy):
    """
    Squeeze-momentum reversal with a configurable volume policy.

    volume_mode:
        off     Original momentum decisions, without volume restrictions.
        filter  Below/equal threshold: allow momentum exits, block entries.
        reverse Below/equal threshold: invert the momentum target direction.

    The baseline is average volume per execution candle over the preceding
    volume_window_days, excluding the current candle. A complete historical
    window is required before either volume-aware mode can enter.

    Unknown volume history never triggers inversion. It blocks new entries
    while retaining the original direction for momentum-driven exits.

    Volume transitions alone do not generate orders. SL/TP behavior and the
    original same-candle protective-exit/re-entry behavior are retained.
    """

    length: int = 20
    mult: float = 2.0
    length_kc: int = 20
    mult_kc: float = 1.5
    use_true_range: bool = True
    stop_loss_pct: float = 0.045
    take_profit_pct: float = 0.0
    retrace_frac: float = 0.17

    volume_mode: str = "reverse"
    volume_window_days: int = 30
    volume_multiplier: float = 0.45
    supports_stop_loss_override = True

    def __post_init__(self) -> None:
        if not isinstance(self.volume_mode, str):
            raise TypeError("volume_mode must be a string")

        self.volume_mode = self.volume_mode.strip().lower()
        if self.volume_mode not in _VOLUME_MODES:
            raise ValueError("volume_mode must be off, filter, or reverse")

        if (
            isinstance(self.volume_window_days, bool)
            or not isinstance(self.volume_window_days, int)
            or self.volume_window_days < 1
        ):
            raise ValueError("volume_window_days must be a positive integer")

        if (
            isinstance(self.volume_multiplier, bool)
            or not isinstance(self.volume_multiplier, (int, float))
            or not isfinite(self.volume_multiplier)
            or self.volume_multiplier < 0
        ):
            raise ValueError("volume_multiplier must be a finite non-negative number")

        self.volume_multiplier = float(self.volume_multiplier)

    @property
    def name(self) -> str:
        return "sqzmom_reversal"

    def warmup_bars(self) -> int:
        # Only momentum needs a fixed warm-up; volume readiness depends on timestamps.
        return max(self.length, self.length_kc) * 3

    def lookback_bars(self, interval: str) -> int:
        momentum_history = max(self.warmup_bars() + 20, 200)
        if self.volume_mode == "off":
            return momentum_history

        step_ms = interval_to_ms(interval)
        window_ms = self.volume_window_days * _DAY_MS

        if step_ms <= 0 or step_ms > window_ms:
            raise ValueError(
                "volume_window_days must span at least one execution candle"
            )

        # Include the current candle plus enough preceding history to cover the
        # entire window, including intervals that do not divide it exactly.
        volume_history = ceil(window_ms / step_ms) + 1
        return max(momentum_history, volume_history)

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()
        source = df["close"]

        basis = source.rolling(self.length).mean()

        # Retained from the existing implementation: BB uses mult_kc, not mult.
        dev = source.rolling(self.length).std(ddof=0) * self.mult_kc
        upper_bb = basis + dev
        lower_bb = basis - dev

        ma = source.rolling(self.length_kc).mean()
        range_ = (
            true_range(df["high"], df["low"], df["close"], handle_na=True)
            if self.use_true_range
            else (df["high"] - df["low"])
        )
        rangema = range_.rolling(self.length_kc).mean()
        upper_kc = ma + rangema * self.mult_kc
        lower_kc = ma - rangema * self.mult_kc

        sqz_on = (lower_bb > lower_kc) & (upper_bb < upper_kc)
        sqz_off = (lower_bb < lower_kc) & (upper_bb > upper_kc)
        no_sqz = (~sqz_on) & (~sqz_off)

        highest_high = df["high"].rolling(self.length_kc).max()
        lowest_low = df["low"].rolling(self.length_kc).min()
        sma_close = df["close"].rolling(self.length_kc).mean()

        val_input = source - (((highest_high + lowest_low) / 2.0 + sma_close) / 2.0)
        val = rolling_linreg_last(val_input, self.length_kc, 0)

        val_prev_nz = val.shift(1).fillna(0.0)
        pos_to_neg = (val < 0) & (val_prev_nz >= 0)
        neg_to_pos = (val > 0) & (val_prev_nz <= 0)

        neg_low_arr = np.full(len(df), np.nan)
        pos_high_arr = np.full(len(df), np.nan)
        current_neg_low = np.nan
        current_pos_high = np.nan

        val_np = val.to_numpy()
        pos_to_neg_np = pos_to_neg.to_numpy()
        neg_to_pos_np = neg_to_pos.to_numpy()

        for i, value in enumerate(val_np):
            if np.isnan(value):
                current_neg_low = np.nan
                current_pos_high = np.nan
                continue

            if value < 0:
                current_neg_low = (
                    value
                    if pos_to_neg_np[i] or np.isnan(current_neg_low)
                    else min(current_neg_low, value)
                )
                neg_low_arr[i] = current_neg_low
                current_pos_high = np.nan
            elif value > 0:
                current_pos_high = (
                    value
                    if neg_to_pos_np[i] or np.isnan(current_pos_high)
                    else max(current_pos_high, value)
                )
                pos_high_arr[i] = current_pos_high
                current_neg_low = np.nan
            else:
                current_neg_low = np.nan
                current_pos_high = np.nan

        neg_low = pd.Series(neg_low_arr, index=df.index)
        pos_high = pd.Series(pos_high_arr, index=df.index)

        buy_level = neg_low * self.retrace_frac
        sell_level = pos_high * self.retrace_frac

        buy_signal = (
            (val < 0)
            & buy_level.notna()
            & buy_level.shift(1).notna()
            & (val >= buy_level)
            & (val.shift(1) < buy_level.shift(1))
        )
        sell_signal = (
            (val > 0)
            & sell_level.notna()
            & sell_level.shift(1).notna()
            & (val <= sell_level)
            & (val.shift(1) > sell_level.shift(1))
        )

        df["basis"] = basis
        df["upper_bb"] = upper_bb
        df["lower_bb"] = lower_bb
        df["upper_kc"] = upper_kc
        df["lower_kc"] = lower_kc
        df["sqz_on"] = sqz_on
        df["sqz_off"] = sqz_off
        df["no_sqz"] = no_sqz
        df["momentum"] = val
        df["neg_low"] = neg_low
        df["pos_high"] = pos_high
        df["buy_level"] = buy_level
        df["sell_level"] = sell_level
        df["buy_signal"] = buy_signal
        df["sell_signal"] = sell_signal

        self._prepare_volume(df)
        return df

    def _prepare_volume(self, df: pd.DataFrame) -> None:
        df["volume_average"] = np.nan
        df["volume_threshold"] = np.nan
        df["volume_ready"] = False
        df["high_volume"] = False

        # With volume disabled, callers need not supply a volume column.
        if self.volume_mode == "off" or df.empty:
            return

        required = {"open_time", "close_time", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"missing volume-policy columns: {', '.join(sorted(missing))}"
            )

        for column in ("open_time", "close_time"):
            values = df[column].to_numpy(dtype=float)
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.floor(values)).all()
            ):
                raise ValueError(f"{column} must contain integer epoch milliseconds")

        volume = df["volume"].to_numpy(dtype=float)
        if not np.isfinite(volume).all() or (volume < 0).any():
            raise ValueError("volume must contain finite non-negative values")

        open_times = df["open_time"].to_numpy(dtype=np.int64)
        close_times = df["close_time"].to_numpy(dtype=np.int64)
        durations = close_times - open_times + 1
        step_ms = int(durations[0])
        window_ms = self.volume_window_days * _DAY_MS

        if step_ms <= 0 or not np.equal(durations, step_ms).all():
            raise ValueError("candles must have a uniform positive duration")
        if step_ms > window_ms:
            raise ValueError(
                "volume_window_days must span at least one execution candle"
            )
        if len(df) > 1 and not np.equal(np.diff(open_times), step_ms).all():
            raise ValueError(
                "volume history must be chronological, unique, and contiguous"
            )

        historical_volume = pd.Series(
            volume,
            index=pd.to_datetime(open_times, unit="ms", utc=True),
        )
        average = historical_volume.rolling(
            pd.Timedelta(milliseconds=window_ms),
            closed="left",
            min_periods=max(1, window_ms // step_ms),
        ).mean()

        complete_history = open_times - open_times[0] >= window_ms
        average_values = average.to_numpy()
        threshold_values = average_values * self.volume_multiplier

        ready = (
            complete_history
            & np.isfinite(average_values)
            & np.isfinite(threshold_values)
        )

        df["volume_average"] = np.where(ready, average_values, np.nan)
        df["volume_threshold"] = np.where(ready, threshold_values, np.nan)
        df["volume_ready"] = ready
        df["high_volume"] = ready & (volume > threshold_values)

    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        return self.decide_with_stop_loss(
            prepared,
            idx,
            position,
            stop_loss_enabled=True,
        )

    def decide_with_stop_loss(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
        *,
        stop_loss_enabled: bool,
    ) -> StrategyDecision:
        row = prepared.iloc[idx]
        momentum = safe_float(row["momentum"])
        buy_level = safe_float(row["buy_level"])
        sell_level = safe_float(row["sell_level"])
        timestamp = int(row["close_time"])
        close_price = float(row["close"])

        decision = StrategyDecision(
            signal=Signal.HOLD,
            actions=[],
            momentum=momentum,
            buy_level=buy_level,
            sell_level=sell_level,
        )

        if momentum is None:
            return decision

        def action(kind: ActionKind, reason: str, signal: Signal) -> StrategyAction:
            return StrategyAction(
                kind=kind,
                reason=reason,
                signal=signal,
                timestamp=timestamp,
                close_price=close_price,
                momentum=momentum,
                buy_level=buy_level,
                sell_level=sell_level,
            )

        remaining_side = position.side if position is not None else None

        if position is not None:
            is_long = position.side == PositionSide.LONG
            stop_price = (
                position.entry_price
                * (1.0 - self.stop_loss_pct if is_long else 1.0 + self.stop_loss_pct)
                if stop_loss_enabled and self.stop_loss_pct > 0
                else None
            )
            take_price = (
                position.entry_price
                * (
                    1.0 + self.take_profit_pct
                    if is_long
                    else 1.0 - self.take_profit_pct
                )
                if self.take_profit_pct > 0
                else None
            )

            stop_hit = stop_price is not None and (
                close_price <= stop_price if is_long else close_price >= stop_price
            )
            take_hit = take_price is not None and (
                close_price >= take_price if is_long else close_price <= take_price
            )

            exit_reason = (
                "stop_loss" if stop_hit else "take_profit" if take_hit else None
            )
            if exit_reason is not None:
                exit_kind = ActionKind.EXIT_LONG if is_long else ActionKind.EXIT_SHORT
                decision.actions.append(action(exit_kind, exit_reason, Signal.HOLD))
                remaining_side = None

        raw_signal = (
            Signal.BUY
            if bool(row["buy_signal"])
            else Signal.SELL
            if bool(row["sell_signal"])
            else Signal.HOLD
        )
        if raw_signal == Signal.HOLD:
            return decision

        volume_ready = False
        high_volume = False
        allow_entries = True
        invert_signal = False

        if self.volume_mode != "off":
            volume_ready = bool(row["volume_ready"])
            high_volume = bool(row["high_volume"])

            allow_entries = volume_ready and (
                high_volume or self.volume_mode == "reverse"
            )
            invert_signal = (
                volume_ready and not high_volume and self.volume_mode == "reverse"
            )

        signal = raw_signal
        if invert_signal:
            signal = Signal.SELL if raw_signal == Signal.BUY else Signal.BUY
        decision.signal = signal

        target_side = PositionSide.LONG if signal == Signal.BUY else PositionSide.SHORT
        target_name = target_side.value

        if remaining_side is not None and remaining_side != target_side:
            exit_kind = (
                ActionKind.EXIT_LONG
                if remaining_side == PositionSide.LONG
                else ActionKind.EXIT_SHORT
            )

            if not allow_entries:
                exit_reason = (
                    "low_volume_momentum_exit"
                    if volume_ready
                    else "volume_history_unavailable_momentum_exit"
                )
            elif invert_signal:
                exit_reason = f"low_volume_reverse_to_{target_name}"
            else:
                exit_reason = f"reverse_to_{target_name}"

            decision.actions.append(action(exit_kind, exit_reason, signal))
            remaining_side = None

        if remaining_side is None and allow_entries:
            entry_kind = (
                ActionKind.ENTER_LONG
                if target_side == PositionSide.LONG
                else ActionKind.ENTER_SHORT
            )
            entry_reason = (
                f"low_volume_reversed_to_{target_name}"
                if invert_signal
                else "buy_signal"
                if signal == Signal.BUY
                else "sell_signal"
            )
            decision.actions.append(action(entry_kind, entry_reason, signal))

        return decision

    def diagnostics(self, row: pd.Series) -> dict[str, Any]:
        current_volume = safe_float(row.get("volume"))
        average_volume = safe_float(row.get("volume_average"))
        threshold = safe_float(row.get("volume_threshold"))

        enabled = self.volume_mode != "off"
        ready = enabled and (
            bool(row.get("volume_ready", False))
            and current_volume is not None
            and average_volume is not None
            and threshold is not None
        )
        high_volume = current_volume > threshold if ready else None
        low_volume = ready and not high_volume

        filter_active = self.volume_mode == "filter" and low_volume
        reverse_active = self.volume_mode == "reverse" and low_volume
        entries_allowed = not enabled or (
            ready and (high_volume or self.volume_mode == "reverse")
        )

        if not enabled:
            state = "disabled"
        elif not ready:
            state = "warming_up"
        elif high_volume:
            state = "normal"
        elif filter_active:
            state = "filtered"
        else:
            state = "reversed"

        relative_volume = (
            current_volume / average_volume if ready and average_volume > 0 else None
        )

        return {
            "volume": {
                "mode": self.volume_mode,
                "window_days": self.volume_window_days,
                "multiplier": self.volume_multiplier,
                "current": current_volume,
                "average": average_volume,
                "threshold": threshold,
                "ready": ready,
                "high_volume": high_volume,
                "relative_volume": relative_volume,
                "filter_active": filter_active,
                "reverse_active": reverse_active,
                "entries_allowed": entries_allowed,
                "state": state,
                "candle_close_time": int(row["close_time"]),
            }
        }
