from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .models import SizeMode, SizingSpec
from .strategies.base import Strategy
from .strategies.sqzmom_lb_reversal import SqzMomLbReversalStrategy

_DEFAULT_BACKTEST_START_DATE = "2026-08-01"
_DEFAULT_BACKTEST_END_DATE = "2026-09-28"
_DEFAULT_SIZING = SizingSpec(mode=SizeMode.BASE_QTY, value=0.3)
_DEFAULT_STRATEGY_KEY = "SqzMomLbReversalStrategy"
_RESERVED_TOP_LEVEL_KEYS = {"backtester_args", "sizing_spec"}


@dataclass(frozen=True)
class StrategyRegistration:
    strategy_cls: type[Strategy]
    default_params: dict[str, Any]


STRATEGY_REGISTRY: dict[str, StrategyRegistration] = {
    "SqzMomLbReversalStrategy": StrategyRegistration(
        strategy_cls=SqzMomLbReversalStrategy,
        default_params={
            "stop_loss_pct": 0.045,
            "take_profit_pct": 0.0,
            "retrace_frac": 0.17,
        },
    ),
}


@dataclass(frozen=True)
class RunOptions:
    strategy_key: str
    strategy_params: dict[str, Any]
    sizing: SizingSpec
    backtester_args: dict[str, Any]

    def build_strategy(self) -> Strategy:
        registration = STRATEGY_REGISTRY[self.strategy_key]
        params = {**registration.default_params, **self.strategy_params}

        try:
            return registration.strategy_cls(**params)
        except TypeError as exc:
            raise ValueError(
                f"invalid params for strategy {self.strategy_key}: {exc}"
            ) from exc


def parse_run_options(payload: Mapping[str, Any] | None) -> RunOptions:
    payload = payload or {}

    if not isinstance(payload, Mapping):
        raise TypeError("request body must be a JSON object")

    strategy_key, strategy_params = _parse_strategy_selection(payload)
    sizing = _parse_sizing_spec(payload.get("sizing_spec"))
    backtester_args = _parse_backtester_args(payload.get("backtester_args"))

    return RunOptions(
        strategy_key=strategy_key,
        strategy_params=strategy_params,
        sizing=sizing,
        backtester_args=backtester_args,
    )


def _parse_strategy_selection(payload: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    strategy_keys = [key for key in payload if key not in _RESERVED_TOP_LEVEL_KEYS]

    if not strategy_keys:
        return _DEFAULT_STRATEGY_KEY, {}

    if len(strategy_keys) != 1:
        raise ValueError("exactly one strategy key may be provided at the top level")

    strategy_key = strategy_keys[0]
    if strategy_key not in STRATEGY_REGISTRY:
        available = ", ".join(sorted(STRATEGY_REGISTRY.keys()))
        raise ValueError(
            f"unknown strategy {strategy_key}; available strategies: {available}"
        )

    raw_params = payload.get(strategy_key) or {}
    if not isinstance(raw_params, Mapping):
        raise TypeError(f"{strategy_key} must be a JSON object")

    return strategy_key, dict(raw_params)


def _parse_sizing_spec(raw: Any) -> SizingSpec:
    if raw is None:
        return _DEFAULT_SIZING

    if not isinstance(raw, Mapping):
        raise TypeError("sizing_spec must be a JSON object")

    unknown = set(raw.keys()) - {"mode", "value"}
    if unknown:
        raise ValueError(f"unsupported sizing_spec keys: {', '.join(sorted(unknown))}")

    mode_raw = raw.get("mode", _DEFAULT_SIZING.mode.value)
    value_raw = raw.get("value", _DEFAULT_SIZING.value)

    try:
        mode = SizeMode(str(mode_raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in SizeMode)
        raise ValueError(f"invalid sizing_spec.mode; expected one of: {valid}") from exc

    return SizingSpec(
        mode=mode,
        value=float(value_raw),
    )


def _parse_backtester_args(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {
            "start_date": _DEFAULT_BACKTEST_START_DATE,
            "end_date": _DEFAULT_BACKTEST_END_DATE,
        }

    if not isinstance(raw, Mapping):
        raise TypeError("backtester_args must be a JSON object")

    unknown = set(raw.keys()) - {"start_date", "end_date"}
    if unknown:
        raise ValueError(
            f"unsupported backtester_args keys: {', '.join(sorted(unknown))}"
        )

    has_start = "start_date" in raw and raw.get("start_date") is not None
    has_end = "end_date" in raw and raw.get("end_date") is not None

    if not has_start and not has_end:
        return {
            "start_date": _DEFAULT_BACKTEST_START_DATE,
            "end_date": _DEFAULT_BACKTEST_END_DATE,
        }

    if not has_start and has_end:
        raise ValueError("backtester_args.end_date requires backtester_args.start_date")

    if has_start and not has_end:
        return {
            "start_date": raw["start_date"],
            "end_date": datetime.now(UTC),
        }

    return {
        "start_date": raw["start_date"],
        "end_date": raw["end_date"],
    }
