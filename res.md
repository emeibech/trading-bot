Got it: **long-only, one entry per position, no pyramiding**.

This preserves the supplied entry/exit conditions:
- Entry from either filtered or aggressive WVF criteria.
- Exit when stochastic `%K` crosses **above** `%D` with `%K > 80`.
- RSI, oversold settings, and plotting/alert switches are omitted because they do not affect orders.
- Optional percentage stops/targets default to `0`.

For simultaneous entry/exit signals: an existing long exits; while flat, the entry can proceed because there is no existing position to close.

Your existing execution timing remains unchanged—backtest/mock fills use the signal candle’s close, unlike TradingView’s usual next-tick market fills. ([tradingview.com](https://www.tradingview.com/pine-script-docs/v5/concepts/strategies/?utm_source=openai))

## 1. Add `trading_algo/strategies/vix_fix_stochastic.py`

```python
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
        wvf_warmup = self.wvf_length + max(
            self.bb_length, self.range_length
        ) - 1
        stochastic_warmup = (
            self.stoch_length + self.smooth_k + self.smooth_d - 2
        )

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
            100.0
            * (close - lowest_low)
            / stochastic_range.where(stochastic_range > 0)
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
        range_high = (
            wvf.rolling(self.range_length).max()
            * self.range_high_fraction
        )

        extreme = (wvf >= upper_band) | (wvf >= range_high)
        previous_extreme = (
            (wvf.shift(1) >= upper_band.shift(1))
            | (wvf.shift(1) >= range_high.shift(1))
        )
        below_both = (wvf < upper_band) & (wvf < range_high)

        recovered = previous_extreme & below_both
        still_elevated = previous_extreme & ~below_both

        up_range = (low > low.shift(1)) & (close > high.shift(1))
        aggressive_up_range = (
            (close > close.shift(1))
            & (close > open_.shift(1))
        )

        price_strength = close > close.shift(self.price_strength)
        below_prior_price = (
            (close < close.shift(self.long_term_lookback))
            | (close < close.shift(self.medium_term_lookback))
        )

        ready = pd.Series(
            np.arange(len(df)) >= self.warmup_bars(),
            index=df.index,
        )

        filtered_entry = (
            ready
            & up_range
            & price_strength
            & below_prior_price
            & recovered
        )
        aggressive_entry = (
            ready
            & aggressive_up_range
            & price_strength
            & below_prior_price
            & still_elevated
        )

        stochastic_cross_up = (
            (k > d)
            & (k.shift(1) <= d.shift(1))
        )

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
        df["sell_signal"] = (
            ready
            & stochastic_cross_up
            & (k > self.stoch_overbought)
        )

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
            raise ValueError("candle high/low must contain the opening and closing prices")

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
            if (
                self.stop_loss_pct > 0
                and favorable_fraction <= -self.stop_loss_pct
            ):
                exit_reason = "stop_loss"
            elif (
                self.take_profit_pct > 0
                and favorable_fraction >= self.take_profit_pct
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
            decision.actions.append(
                action(ActionKind.ENTER_LONG, reason, Signal.BUY)
            )
        elif bool(row["sell_signal"]):
            decision.signal = Signal.SELL

        return decision
```

## 2. Exports and registration

Replace `trading_algo/strategies/__init__.py`:

```python
from .base import Strategy
from .bollinger_rsi import BollingerRsiStrategy
from .daily_close_comparison import DailyCloseComparisonStrategy
from .flawless_victory import FlawlessVictoryStrategy
from .open_close_cross import OpenCloseCrossStrategy
from .sqzmom_reversal import SqzMomReversalStrategy
from .vix_fix_stochastic import VixFixStochasticStrategy

__all__ = [
    "BollingerRsiStrategy",
    "DailyCloseComparisonStrategy",
    "FlawlessVictoryStrategy",
    "OpenCloseCrossStrategy",
    "SqzMomReversalStrategy",
    "VixFixStochasticStrategy",
    "Strategy",
]
```

In `runtime_options.py`:

- Add `from .strategies.vix_fix_stochastic import VixFixStochasticStrategy`
- Add this registry entry:

`VixFixStochasticStrategy.__name__: StrategyRegistration(strategy_cls=VixFixStochasticStrategy, default_params={}),`

## 3. Add `tests/test_vix_fix_stochastic.py`

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_algo.models import (
    ActionKind,
    MarketType,
    Position,
    PositionSide,
    Signal,
)
from trading_algo.runtime_options import parse_run_options
from trading_algo.strategies.vix_fix_stochastic import VixFixStochasticStrategy


def candles(closes: list[float] | np.ndarray) -> pd.DataFrame:
    close = np.asarray(closes, dtype=float)
    interval_ms = 900_000
    start = int(pd.Timestamp("2026-02-09", tz="UTC").timestamp() * 1000)
    open_time = start + np.arange(len(close), dtype=np.int64) * interval_ms

    return pd.DataFrame(
        {
            "open_time": open_time,
            "close_time": open_time + interval_ms - 1,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        }
    )


def position(side: PositionSide = PositionSide.LONG) -> Position:
    return Position(
        side=side,
        qty=1.0,
        entry_price=100.0,
        entry_time=0,
        symbol="TEST",
        market_type=MarketType.USDM_FUTURES,
    )


def entry_candles(aggressive: bool) -> pd.DataFrame:
    closes = np.full(80, 100.0)
    closes[-4:] = (
        [55.0, 58.0, 50.0, 60.0]
        if aggressive
        else [80.0, 85.0, 50.0, 90.0]
    )
    frame = candles(closes)

    frame.loc[78, ["open", "high", "low", "close"]] = [51.0, 55.0, 45.0, 50.0]
    frame.loc[79, ["open", "high", "low", "close"]] = (
        [55.0, 65.0, 46.0, 60.0]
        if aggressive
        else [89.0, 91.0, 89.0, 90.0]
    )
    return frame


def test_registration_and_defaults() -> None:
    options = parse_run_options({"VixFixStochasticStrategy": {}})
    strategy = options.build_strategy()

    assert isinstance(strategy, VixFixStochasticStrategy)
    assert strategy.stoch_length == 14
    assert strategy.wvf_length == 22
    assert strategy.range_length == 50
    assert strategy.warmup_bars() == 71
    assert strategy.stop_loss_pct == 0
    assert strategy.take_profit_pct == 0


def test_wvf_and_threshold_formulas() -> None:
    frame = candles(np.linspace(100.0, 120.0, 100))
    strategy = VixFixStochasticStrategy()
    prepared = strategy.prepare(frame)

    highest_close = frame["close"].rolling(22).max()
    expected_wvf = 100.0 * (highest_close - frame["low"]) / highest_close
    window = expected_wvf.iloc[-20:]

    assert prepared["wvf"].iloc[-1] == pytest.approx(expected_wvf.iloc[-1])
    assert prepared["wvf_upper_band"].iloc[-1] == pytest.approx(
        window.mean() + 2.0 * window.std(ddof=0)
    )
    assert prepared["wvf_range_high"].iloc[-1] == pytest.approx(
        expected_wvf.iloc[-50:].max() * 0.85
    )


def test_price_stochastic_and_smoothing() -> None:
    frame = candles(np.linspace(2.0, 8.0, 30))
    frame["high"] = 10.0
    frame["low"] = 1.0

    prepared = VixFixStochasticStrategy().prepare(frame)
    expected_raw = 100.0 * (frame["close"] - 1.0) / 9.0
    expected_k = expected_raw.iloc[-3:].mean()
    expected_d = np.mean(
        [
            expected_raw.iloc[end - 3:end].mean()
            for end in (28, 29, 30)
        ]
    )

    assert prepared["stoch_raw"].iloc[-1] == pytest.approx(expected_raw.iloc[-1])
    assert prepared["stoch_k"].iloc[-1] == pytest.approx(expected_k)
    assert prepared["stoch_d"].iloc[-1] == pytest.approx(expected_d)


@pytest.mark.parametrize(
    ("aggressive", "expected_reason"),
    [
        (False, "wvf_filtered_entry"),
        (True, "wvf_aggressive_entry"),
    ],
)
def test_entry_conditions_and_no_pyramiding(
    aggressive: bool,
    expected_reason: str,
) -> None:
    strategy = VixFixStochasticStrategy()
    prepared = strategy.prepare(entry_candles(aggressive))
    row = prepared.iloc[-1]

    assert bool(row["filtered_entry"]) == (not aggressive)
    assert bool(row["aggressive_entry"]) == aggressive
    assert row["buy_signal"]

    flat = strategy.decide(prepared, len(prepared) - 1, None)
    long = strategy.decide(prepared, len(prepared) - 1, position())

    assert [action.kind for action in flat.actions] == [ActionKind.ENTER_LONG]
    assert flat.actions[0].reason == expected_reason
    assert long.signal == Signal.BUY
    assert long.actions == []


@pytest.mark.parametrize(
    ("last_raw_values", "expected_exit"),
    [
        ([95.0, 85.0, 90.0], True),
        ([85.0, 95.0, 90.0], False),
    ],
)
def test_exit_uses_upward_not_downward_stochastic_cross(
    last_raw_values: list[float],
    expected_exit: bool,
) -> None:
    closes = np.full(45, 5.0)
    closes[-3:] = 1.0 + 9.0 * np.asarray(last_raw_values) / 100.0
    frame = candles(closes)
    frame["high"] = 10.0
    frame["low"] = 1.0

    strategy = VixFixStochasticStrategy(
        stoch_length=1,
        smooth_k=1,
        smooth_d=2,
        wvf_length=1,
        bb_length=1,
        range_length=1,
    )
    prepared = strategy.prepare(frame)
    decision = strategy.decide(prepared, len(prepared) - 1, position())

    assert bool(prepared["sell_signal"].iloc[-1]) == expected_exit
    assert [action.kind for action in decision.actions] == (
        [ActionKind.EXIT_LONG] if expected_exit else []
    )


def test_simultaneous_signals_depend_on_existing_position() -> None:
    strategy = VixFixStochasticStrategy()
    prepared = strategy.prepare(entry_candles(False))
    prepared.loc[79, "sell_signal"] = True

    flat = strategy.decide(prepared, 79, None)
    long = strategy.decide(prepared, 79, position())

    assert [action.kind for action in flat.actions] == [ActionKind.ENTER_LONG]
    assert [action.kind for action in long.actions] == [ActionKind.EXIT_LONG]


def test_zero_range_stochastic_is_not_filled_with_zero() -> None:
    frame = candles([100.0] * 100)
    frame["high"] = 100.0
    frame["low"] = 100.0

    prepared = VixFixStochasticStrategy().prepare(frame)

    assert prepared["stoch_raw"].isna().all()
    assert prepared["stoch_k"].isna().all()
    assert prepared["stoch_d"].isna().all()
    assert not prepared["sell_signal"].any()


def test_stochastic_sma_ignores_unavailable_observations() -> None:
    source = pd.Series([10.0, np.nan, 20.0, np.nan, 30.0])
    result = VixFixStochasticStrategy._sma_available(source, 2)

    np.testing.assert_allclose(
        result.to_numpy(),
        [np.nan, np.nan, 15.0, 15.0, 25.0],
        equal_nan=True,
    )


def test_prepare_is_causal() -> None:
    random = np.random.default_rng(42)
    frame = candles(100.0 + random.normal(0.0, 8.0, size=180))
    strategy = VixFixStochasticStrategy()
    complete = strategy.prepare(frame)
    columns = [
        column for column in complete.columns
        if column not in frame.columns
    ]

    for stop in (1, 14, 22, 40, 71, 72, 99, 179):
        prefix = strategy.prepare(frame.iloc[:stop])
        pd.testing.assert_frame_equal(
            prefix[columns],
            complete.iloc[:stop][columns],
        )


@pytest.mark.parametrize(
    ("price", "params", "reason"),
    [
        (95.0, {"stop_loss_pct": 0.05}, "stop_loss"),
        (110.0, {"take_profit_pct": 0.10}, "take_profit"),
    ],
)
def test_protective_exits_before_indicator_warmup(
    price: float,
    params: dict,
    reason: str,
) -> None:
    strategy = VixFixStochasticStrategy(**params)
    prepared = strategy.prepare(candles([price]))
    prepared.loc[0, "buy_signal"] = True

    decision = strategy.decide(prepared, 0, position())

    assert decision.signal == Signal.HOLD
    assert len(decision.actions) == 1
    assert decision.actions[0].kind == ActionKind.EXIT_LONG
    assert decision.actions[0].reason == reason


def test_existing_short_is_not_managed() -> None:
    strategy = VixFixStochasticStrategy()
    prepared = strategy.prepare(entry_candles(False))

    decision = strategy.decide(prepared, 79, position(PositionSide.SHORT))

    assert decision.signal == Signal.HOLD
    assert decision.actions == []


def test_missing_candles_are_rejected() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        VixFixStochasticStrategy().prepare(candles([100.0] * 80).drop(index=3))


@pytest.mark.parametrize(
    "params",
    [
        {"stoch_length": 0},
        {"smooth_k": True},
        {"smooth_d": 0},
        {"wvf_length": 0},
        {"bb_mult": 0.5},
        {"bb_mult": 6},
        {"range_high_fraction": 0},
        {"range_high_fraction": 1.1},
        {"long_term_lookback": 24},
        {"medium_term_lookback": 21},
        {"price_strength": 10},
        {"stop_loss_pct": -0.01},
        {"take_profit_pct": 1},
        {"stoch_overbought": float("nan")},
    ],
)
def test_invalid_configuration_is_rejected(params: dict) -> None:
    with pytest.raises(ValueError):
        VixFixStochasticStrategy(**params)
```

Run:

```bash
pytest -q tests/test_vix_fix_stochastic.py
```

I haven’t executed these tests in your environment. They cover signal calculations, causality, and single-entry behavior—not numerical parity against a TradingView export.

## Example backtest request

POST to `/?mode=backtest`:

```json
{
  "VixFixStochasticStrategy": {
    "stoch_length": 14,
    "stoch_overbought": 80,
    "smooth_k": 3,
    "smooth_d": 3,
    "wvf_length": 22,
    "bb_length": 20,
    "bb_mult": 2.0,
    "range_length": 50,
    "range_high_fraction": 0.85,
    "long_term_lookback": 40,
    "medium_term_lookback": 14,
    "price_strength": 3,
    "stop_loss_pct": 0.0,
    "take_profit_pct": 0.0
  },
  "symbol": "ETHUSDC",
  "interval": "15m",
  "market_type": "usdm_futures",
  "leverage": 1,
  "sizing_spec": {
    "mode": "quote_value",
    "value": 20
  },
  "backtester_args": {
    "start_date": "2026-02-01",
    "end_date": "2026-03-01",
    "initial_balance": 160,
    "fee_bps": 2
  }
}
```

Sizing remains controlled by `sizing_spec`; neither the original 3%-of-equity setting nor its initial capital is silently applied.