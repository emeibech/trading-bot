from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isfinite
from typing import Any

from .backtesting.date_range import BacktestDateRange, BacktestInterval
from .execution.entry_policy import validate_entry_offset
from .execution.position_risk import TrailingStopLoss
from .models import MarketType, SizeMode, SizingSpec
from .strategies.base import Strategy
from .strategies.bollinger_rsi import BollingerRsiStrategy
from .strategies.bollinger_rsi_oversold import BollingerRsiOversoldStrategy
from .strategies.daily_close_comparison import DailyCloseComparisonStrategy
from .strategies.flawless_victory import FlawlessVictoryStrategy
from .strategies.open_close_cross import OpenCloseCrossStrategy
from .strategies.sqzmom_reversal import SqzMomReversalStrategy
from .strategies.vix_fix_stochastic import VixFixStochasticStrategy
from .utils import interval_to_ms, normalize_interval

_DEFAULT_BACKTEST_START_DATE = "2026-08-01"
_DEFAULT_BACKTEST_END_DATE = "2026-09-28"
_DEFAULT_STRATEGY_KEY = "SqzMomReversalStrategy"

_DEFAULT_SYMBOL = "ETHUSDC"
_DEFAULT_LEVERAGE = 10
_DEFAULT_INTERVAL = "15m"
_DEFAULT_MARKET_TYPE = MarketType.USDM_FUTURES
_DEFAULT_SIZE_MODE = SizeMode.QUOTE_VALUE
_DEFAULT_SIZE_VALUE = 800

_SUPPORTED_MARKET_TYPES = {
    MarketType.SPOT,
    MarketType.USDM_FUTURES,
}

_RESERVED_TOP_LEVEL_KEYS = {
    "backtester_args",
    "backtest_interval",
    "sizing_spec",
    "symbol",
    "leverage",
    "interval",
    "market_type",
    "exchange_req_max_retries",
    "entry_offset",
    "trailing_stop_loss",
    "binance_credentials",
}


@dataclass(frozen=True)
class StrategyRegistration:
    strategy_cls: type[Strategy]
    default_params: dict[str, Any]


STRATEGY_REGISTRY: dict[str, StrategyRegistration] = {
    SqzMomReversalStrategy.__name__: StrategyRegistration(
        strategy_cls=SqzMomReversalStrategy,
        default_params={
            "stop_loss_pct": 0.036,
            "take_profit_pct": 0.0,
            "retrace_frac": 0.17,
            "volume_mode": "reverse",
            "volume_window_days": 30,
            "volume_multiplier": 0.45,
        },
    ),
    OpenCloseCrossStrategy.__name__: StrategyRegistration(
        strategy_cls=OpenCloseCrossStrategy, default_params={}
    ),
    DailyCloseComparisonStrategy.__name__: StrategyRegistration(
        strategy_cls=DailyCloseComparisonStrategy, default_params={}
    ),
    FlawlessVictoryStrategy.__name__: StrategyRegistration(
        strategy_cls=FlawlessVictoryStrategy, default_params={}
    ),
    BollingerRsiStrategy.__name__: StrategyRegistration(
        strategy_cls=BollingerRsiStrategy, default_params={}
    ),
    VixFixStochasticStrategy.__name__: StrategyRegistration(
        strategy_cls=VixFixStochasticStrategy, default_params={}
    ),
    BollingerRsiOversoldStrategy.__name__: StrategyRegistration(
        strategy_cls=BollingerRsiOversoldStrategy, default_params={}
    ),
}


@dataclass(frozen=True)
class BinanceCredentials:
    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)

    def __post_init__(self) -> None:
        for name in ("api_key", "api_secret"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"binance_credentials.{name} must be a non-empty string"
                )

            object.__setattr__(self, name, value.strip())

    @classmethod
    def from_request(cls, raw: Any) -> BinanceCredentials:
        if not isinstance(raw, Mapping):
            raise TypeError("binance_credentials must be a JSON object")

        if set(raw) != {"api_key", "api_secret"}:
            raise ValueError(
                "binance_credentials must contain exactly api_key and api_secret"
            )

        return cls(
            api_key=raw["api_key"],
            api_secret=raw["api_secret"],
        )


@dataclass(frozen=True)
class RunOptions:
    strategy_key: str
    strategy_params: dict[str, Any]
    sizing: SizingSpec
    backtester_args: dict[str, Any]
    symbol: str
    leverage: int
    interval: str
    market_type: MarketType
    backtest_interval: BacktestInterval | None = None
    exchange_req_max_retries: int | None = None
    entry_offset: float = 0.0
    trailing_stop_loss: TrailingStopLoss | None = None
    binance_credentials: BinanceCredentials | None = field(
        default=None,
        repr=False,
    )

    def build_strategy(self) -> Strategy:
        """Create a fresh strategy, applying request overrides to registry defaults."""
        registration = STRATEGY_REGISTRY[self.strategy_key]
        params = {
            **registration.default_params,
            **self.strategy_params,
        }

        try:
            return registration.strategy_cls(**params)
        except TypeError as exc:
            raise ValueError(
                f"invalid params for strategy {self.strategy_key}: {exc}"
            ) from exc


def parse_run_options(payload: Mapping[str, Any] | None) -> RunOptions:
    """Parse a run without constructing a strategy or contacting Binance.

    Any top-level key outside _RESERVED_TOP_LEVEL_KEYS selects a strategy.
    Reserve new shared options there so they aren't treated as strategy names.
    Mode-specific credential checks happen during dispatch.
    """
    if payload is None:
        payload = {}

    if not isinstance(payload, Mapping):
        raise TypeError("request body must be a JSON object")

    credentials = (
        BinanceCredentials.from_request(payload["binance_credentials"])
        if "binance_credentials" in payload
        else None
    )

    entry_offset = validate_entry_offset(payload.get("entry_offset", 0.0))
    trailing_stop_loss = TrailingStopLoss.from_request(
        payload.get("trailing_stop_loss")
    )
    strategy_key, strategy_params = _parse_strategy_selection(payload)
    sizing = _parse_sizing_spec(payload.get("sizing_spec"))
    backtester_args = _parse_backtester_args(payload.get("backtester_args"))
    symbol, leverage, interval, market_type = _parse_market_options(payload)
    backtest_interval = _parse_backtest_interval(payload.get("backtest_interval"))

    if (
        trailing_stop_loss is not None
        and not STRATEGY_REGISTRY[strategy_key].strategy_cls.supports_stop_loss_override
    ):
        raise ValueError(
            f"strategy {strategy_key} does not support external stop-loss overrides"
        )

    max_retries = payload.get("exchange_req_max_retries")
    if max_retries is not None and (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or max_retries < 0
    ):
        raise ValueError("exchange_req_max_retries must be a non-negative integer")

    return RunOptions(
        strategy_key=strategy_key,
        strategy_params=strategy_params,
        sizing=sizing,
        backtester_args=backtester_args,
        symbol=symbol,
        leverage=leverage,
        interval=interval,
        market_type=market_type,
        backtest_interval=backtest_interval,
        exchange_req_max_retries=max_retries,
        entry_offset=entry_offset,
        trailing_stop_loss=trailing_stop_loss,
        binance_credentials=credentials,
    )


def _parse_strategy_selection(
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    strategy_keys = [key for key in payload if key not in _RESERVED_TOP_LEVEL_KEYS]

    if not strategy_keys:
        return _DEFAULT_STRATEGY_KEY, {}

    if len(strategy_keys) != 1:
        raise ValueError("exactly one strategy key may be provided at the top level")

    strategy_key = strategy_keys[0]
    if strategy_key not in STRATEGY_REGISTRY:
        available = ", ".join(sorted(STRATEGY_REGISTRY))
        raise ValueError(
            f"unknown strategy {strategy_key}; available strategies: {available}"
        )

    raw_params = payload[strategy_key]
    if not isinstance(raw_params, Mapping):
        raise TypeError(f"{strategy_key} must be a JSON object")

    return strategy_key, dict(raw_params)


def _parse_sizing_spec(raw: Any) -> SizingSpec:
    if raw is None:
        return SizingSpec(
            mode=_DEFAULT_SIZE_MODE,
            value=_DEFAULT_SIZE_VALUE,
        )

    if not isinstance(raw, Mapping):
        raise TypeError("sizing_spec must be a JSON object")

    unknown = set(raw) - {"mode", "value"}
    if unknown:
        raise ValueError(f"unsupported sizing_spec keys: {', '.join(sorted(unknown))}")

    mode_raw = raw.get("mode", _DEFAULT_SIZE_MODE.value)
    value_raw = raw.get("value", _DEFAULT_SIZE_VALUE)

    try:
        mode = SizeMode(str(mode_raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(mode.value for mode in SizeMode)
        raise ValueError(f"invalid sizing_spec.mode; expected one of: {valid}") from exc

    try:
        value = float(value_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("sizing_spec.value must be a number") from exc

    return SizingSpec(mode=mode, value=value)


def _parse_backtester_args(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    elif not isinstance(raw, Mapping):
        raise ValueError("backtester_args must be a JSON object")

    unknown = set(raw) - {
        "start_date",
        "end_date",
        "initial_balance",
        "fee_bps",
    }
    if unknown:
        raise ValueError(
            f"unsupported backtester_args keys: {', '.join(sorted(unknown))}"
        )

    has_start = raw.get("start_date") is not None
    has_end = raw.get("end_date") is not None

    if not has_start:
        if has_end:
            raise ValueError("backtester_args.end_date requires backtester_args.start_date")
        args = {
            "start_date": _DEFAULT_BACKTEST_START_DATE,
            "end_date": _DEFAULT_BACKTEST_END_DATE,
        }
    else:
        args = {
            "start_date": raw["start_date"],
            "end_date": raw["end_date"] if has_end else datetime.now(UTC),
        }

    for key in ("initial_balance", "fee_bps"):
        value = raw.get(key)
        if value is None:
            continue

        error = f"backtester_args.{key} must be a finite non-negative number"
        if isinstance(value, bool):
            raise TypeError(error)

        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error) from exc

        if not isfinite(value) or value < 0:
            raise ValueError(error)

        args[key] = value

    # Validate before creating sessions or contacting the exchange.
    BacktestDateRange.from_dates(
        args["start_date"],
        args["end_date"],
    )
    return args


def _parse_backtest_interval(raw: Any) -> BacktestInterval | None:
    if raw is None:
        return None

    valid = ", ".join(interval.value for interval in BacktestInterval)

    if not isinstance(raw, str):
        raise TypeError(f"backtest_interval must be null or one of: {valid}")

    try:
        return BacktestInterval(raw)
    except ValueError as exc:
        raise ValueError(f"backtest_interval must be null or one of: {valid}") from exc


def _parse_market_options(
    payload: Mapping[str, Any],
) -> tuple[str, int, str, MarketType]:
    symbol_raw = payload.get("symbol", _DEFAULT_SYMBOL)
    if not isinstance(symbol_raw, str) or not symbol_raw.strip():
        raise ValueError("symbol must be a non-empty string")
    symbol = symbol_raw.strip().upper()

    leverage = payload.get("leverage", _DEFAULT_LEVERAGE)
    if isinstance(leverage, bool) or not isinstance(leverage, int) or leverage < 1:
        raise ValueError("leverage must be an integer greater than or equal to 1")

    interval_raw = payload.get("interval", _DEFAULT_INTERVAL)
    if not isinstance(interval_raw, str) or not interval_raw.strip():
        raise ValueError("interval must be a non-empty string")

    interval = normalize_interval(interval_raw)
    try:
        interval_ms = interval_to_ms(interval)
    except (ValueError, IndexError) as exc:
        raise ValueError(
            "interval must be a positive duration supported by this "
            "application, such as 15m, 1h, or 1d"
        ) from exc

    if interval_ms <= 0:
        raise ValueError("interval must be a positive duration")

    market_raw = payload.get("market_type", _DEFAULT_MARKET_TYPE.value)
    if not isinstance(market_raw, str):
        raise TypeError("market_type must be a string")

    try:
        market_type = MarketType(market_raw.strip().lower())
    except ValueError as exc:
        raise ValueError("market_type must be one of: spot, usdm_futures") from exc

    if market_type not in _SUPPORTED_MARKET_TYPES:
        raise ValueError("market_type must be one of: spot, usdm_futures")

    if market_type == MarketType.SPOT and leverage != 1:
        raise ValueError("spot requires leverage=1")

    return symbol, leverage, interval, market_type
