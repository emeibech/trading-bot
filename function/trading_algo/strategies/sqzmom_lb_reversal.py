from __future__ import annotations

from dataclasses import dataclass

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
from ..strategies.base import Strategy
from ..utils import rolling_linreg_last, safe_float, true_range


@dataclass
class SqzMomLbReversalStrategy(Strategy):
    length: int = 20
    mult: float = 2.0
    length_kc: int = 20
    mult_kc: float = 1.5
    use_true_range: bool = True
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.0
    retrace_frac: float = 0.17

    @property
    def name(self) -> str:
        return "sqzmom_lb_reversal_quarter"

    def warmup_bars(self) -> int:
        return max(self.length, self.length_kc) * 3

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        df = candles.copy()
        source = df["close"]

        basis = source.rolling(self.length).mean()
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

        for i, v in enumerate(val_np):
            if np.isnan(v):
                current_neg_low = np.nan
                current_pos_high = np.nan
                continue

            if v < 0:
                current_neg_low = (
                    v
                    if pos_to_neg_np[i] or np.isnan(current_neg_low)
                    else min(current_neg_low, v)
                )
                neg_low_arr[i] = current_neg_low
                current_pos_high = np.nan
            elif v > 0:
                current_pos_high = (
                    v
                    if neg_to_pos_np[i] or np.isnan(current_pos_high)
                    else max(current_pos_high, v)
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

        return df

    def decide(
        self, prepared: pd.DataFrame, idx: int, position: Position | None
    ) -> StrategyDecision:
        row = prepared.iloc[idx]
        momentum = safe_float(row["momentum"])
        buy_level = safe_float(row["buy_level"])
        sell_level = safe_float(row["sell_level"])
        ts = int(row["close_time"])
        close_price = float(row["close"])

        if momentum is None:
            return StrategyDecision(
                signal=Signal.HOLD,
                actions=[],
                momentum=None,
                buy_level=buy_level,
                sell_level=sell_level,
            )

        actions: list[StrategyAction] = []
        temp_position = position

        if temp_position is not None:
            if temp_position.side == PositionSide.LONG:
                stop_price = (
                    temp_position.entry_price * (1.0 - self.stop_loss_pct)
                    if self.stop_loss_pct > 0
                    else None
                )
                take_price = (
                    temp_position.entry_price * (1.0 + self.take_profit_pct)
                    if self.take_profit_pct > 0
                    else None
                )

                if stop_price is not None and close_price <= stop_price:
                    actions.append(
                        StrategyAction(
                            kind=ActionKind.EXIT_LONG,
                            reason="stop_loss",
                            signal=Signal.HOLD,
                            timestamp=ts,
                            close_price=close_price,
                            momentum=momentum,
                            buy_level=buy_level,
                            sell_level=sell_level,
                        )
                    )
                    temp_position = None
                elif take_price is not None and close_price >= take_price:
                    actions.append(
                        StrategyAction(
                            kind=ActionKind.EXIT_LONG,
                            reason="take_profit",
                            signal=Signal.HOLD,
                            timestamp=ts,
                            close_price=close_price,
                            momentum=momentum,
                            buy_level=buy_level,
                            sell_level=sell_level,
                        )
                    )
                    temp_position = None

            elif temp_position.side == PositionSide.SHORT:
                stop_price = (
                    temp_position.entry_price * (1.0 + self.stop_loss_pct)
                    if self.stop_loss_pct > 0
                    else None
                )
                take_price = (
                    temp_position.entry_price * (1.0 - self.take_profit_pct)
                    if self.take_profit_pct > 0
                    else None
                )

                if stop_price is not None and close_price >= stop_price:
                    actions.append(
                        StrategyAction(
                            kind=ActionKind.EXIT_SHORT,
                            reason="stop_loss",
                            signal=Signal.HOLD,
                            timestamp=ts,
                            close_price=close_price,
                            momentum=momentum,
                            buy_level=buy_level,
                            sell_level=sell_level,
                        )
                    )
                    temp_position = None
                elif take_price is not None and close_price <= take_price:
                    actions.append(
                        StrategyAction(
                            kind=ActionKind.EXIT_SHORT,
                            reason="take_profit",
                            signal=Signal.HOLD,
                            timestamp=ts,
                            close_price=close_price,
                            momentum=momentum,
                            buy_level=buy_level,
                            sell_level=sell_level,
                        )
                    )
                    temp_position = None

        buy_signal = bool(row["buy_signal"])
        sell_signal = bool(row["sell_signal"])
        signal = Signal.HOLD

        if buy_signal:
            signal = Signal.BUY

            if temp_position is not None and temp_position.side == PositionSide.SHORT:
                actions.append(
                    StrategyAction(
                        kind=ActionKind.EXIT_SHORT,
                        reason="reverse_to_long",
                        signal=Signal.BUY,
                        timestamp=ts,
                        close_price=close_price,
                        momentum=momentum,
                        buy_level=buy_level,
                        sell_level=sell_level,
                    )
                )
                temp_position = None

            if temp_position is None:
                actions.append(
                    StrategyAction(
                        kind=ActionKind.ENTER_LONG,
                        reason="buy_signal",
                        signal=Signal.BUY,
                        timestamp=ts,
                        close_price=close_price,
                        momentum=momentum,
                        buy_level=buy_level,
                        sell_level=sell_level,
                    )
                )

        elif sell_signal:
            signal = Signal.SELL

            if temp_position is not None and temp_position.side == PositionSide.LONG:
                actions.append(
                    StrategyAction(
                        kind=ActionKind.EXIT_LONG,
                        reason="reverse_to_short",
                        signal=Signal.SELL,
                        timestamp=ts,
                        close_price=close_price,
                        momentum=momentum,
                        buy_level=buy_level,
                        sell_level=sell_level,
                    )
                )
                temp_position = None

            if temp_position is None:
                actions.append(
                    StrategyAction(
                        kind=ActionKind.ENTER_SHORT,
                        reason="sell_signal",
                        signal=Signal.SELL,
                        timestamp=ts,
                        close_price=close_price,
                        momentum=momentum,
                        buy_level=buy_level,
                        sell_level=sell_level,
                    )
                )

        return StrategyDecision(
            signal=signal,
            actions=actions,
            momentum=momentum,
            buy_level=buy_level,
            sell_level=sell_level,
        )
