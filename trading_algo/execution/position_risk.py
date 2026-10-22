from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any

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
from ..utils import safe_float


def _percentage(value: Any, *, name: str, allow_zero: bool) -> float:
    lower_bound = "greater than or equal to 0" if allow_zero else "greater than 0"
    error = f"{name} must be a finite number {lower_bound} and less than 1"

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(error)

    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(error) from exc

    if (
        not isfinite(number)
        or number >= 1
        or number < 0
        or (not allow_zero and number == 0)
    ):
        raise ValueError(error)

    return number


@dataclass(frozen=True)
class TrailingStopLoss:
    """
    Fractions of entry price, independent of leverage.

    activation_pct may be zero. pct_from_high must be positive.
    For shorts, pct_from_high is the distance above the lowest close.
    """

    activation_pct: float
    pct_from_high: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "activation_pct",
            _percentage(
                self.activation_pct,
                name="trailing_stop_loss.activation_pct",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "pct_from_high",
            _percentage(
                self.pct_from_high,
                name="trailing_stop_loss.pct_from_high",
                allow_zero=False,
            ),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "activation_pct": self.activation_pct,
            "pct_from_high": self.pct_from_high,
        }

    @classmethod
    def from_request(cls, raw: Any) -> TrailingStopLoss | None:
        if raw is None:
            return None

        if not isinstance(raw, Mapping):
            raise TypeError("trailing_stop_loss must be a JSON object or null")

        required = {"activation_pct", "pct_from_high"}
        unknown = set(raw) - required
        missing = required - set(raw)

        if unknown:
            raise ValueError(
                "unsupported trailing_stop_loss keys: " + ", ".join(sorted(unknown))
            )

        if missing:
            raise ValueError(
                "missing trailing_stop_loss keys: " + ", ".join(sorted(missing))
            )

        return cls(
            activation_pct=raw["activation_pct"],
            pct_from_high=raw["pct_from_high"],
        )


class PositionRiskManager:
    """
    Coordinate an external trailing stop with a strategy's own protective stop.

    Tracking belongs to a position lifecycle, not a strategy instance. Quantity
    changes and futures update timestamps do not reset an existing trail.

    Additional fills may change the weighted entry price. Future calculations
    use that price, but an established stop is never loosened.

    A triggered exit remains pending until the position disappears. This lets
    execution retry or finish a partially filled protective exit safely.
    """

    def __init__(
        self,
        config: TrailingStopLoss | None,
        strategy: Strategy,
    ) -> None:
        self.config = config
        self.strategy = strategy
        self._tracking: dict[str, Any] | None = None

        if config is not None and not strategy.supports_stop_loss_override:
            raise ValueError(
                f"strategy {strategy.name} does not support external "
                "stop-loss overrides"
            )

    def restore(self, saved: dict[str, Any] | None) -> None:
        if not saved:
            return

        expected_config = self.config.to_dict() if self.config else None
        tracking = saved.get("tracking")

        if tracking is not None and saved.get("config") != expected_config:
            raise ValueError(
                "cannot change trailing_stop_loss while restoring tracked "
                "position state"
            )

        self._tracking = deepcopy(tracking) if self.config else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict() if self.config else None,
            "tracking": deepcopy(self._tracking),
        }

    @property
    def exit_pending(self) -> bool:
        return bool(self._tracking and self._tracking["triggered"])

    def sync_position(self, position: Position | None) -> None:
        if self.config is None or position is None:
            self._tracking = None
            return

        identity = {
            "symbol": position.symbol,
            "market_type": position.market_type.value,
            "side": position.side.value,
        }

        if self._tracking is None or self._tracking["identity"] != identity:
            self._tracking = {
                "identity": identity,
                "entry_time": position.entry_time,
                "entry_price": position.entry_price,
                "best_close": None,
                "active": False,
                "stop_price": None,
                "triggered": False,
                "trigger_time": None,
                "last_close_time": None,
            }
        else:
            self._tracking["entry_price"] = position.entry_price

    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        self.sync_position(position)
        row = prepared.iloc[idx]

        if position is not None and self.config is not None:
            self._observe_close(
                close_price=float(row["close"]),
                close_time=int(row["close_time"]),
                position=position,
            )

        if self.exit_pending:
            assert position is not None

            momentum = safe_float(row.get("momentum"))
            buy_level = safe_float(row.get("buy_level"))
            sell_level = safe_float(row.get("sell_level"))

            return StrategyDecision(
                signal=Signal.HOLD,
                actions=[
                    StrategyAction(
                        kind=(
                            ActionKind.EXIT_LONG
                            if position.side == PositionSide.LONG
                            else ActionKind.EXIT_SHORT
                        ),
                        reason="trailing_stop_loss",
                        signal=Signal.HOLD,
                        timestamp=int(row["close_time"]),
                        close_price=float(row["close"]),
                        momentum=momentum,
                        buy_level=buy_level,
                        sell_level=sell_level,
                    )
                ],
                momentum=momentum,
                buy_level=buy_level,
                sell_level=sell_level,
            )

        trailing_active = bool(self._tracking and self._tracking["active"])

        return self.strategy.decide_with_stop_loss(
            prepared,
            idx,
            position,
            stop_loss_enabled=not trailing_active,
        )

    def _observe_close(
        self,
        *,
        close_price: float,
        close_time: int,
        position: Position,
    ) -> None:
        tracking = self._tracking
        config = self.config
        assert tracking is not None
        assert config is not None

        if not isfinite(close_price) or close_price <= 0:
            raise ValueError("trailing-stop close price must be positive and finite")

        if tracking["triggered"]:
            return

        # A candle that closed before entry cannot activate or move the trail.
        if close_time <= int(tracking["entry_time"]):
            return

        previous_time = tracking["last_close_time"]
        if previous_time is not None and close_time <= int(previous_time):
            return

        tracking["last_close_time"] = close_time

        entry_price = position.entry_price
        is_long = position.side == PositionSide.LONG
        previous_best = tracking["best_close"]

        if previous_best is None:
            best_close = close_price
        else:
            best_close = (
                max(float(previous_best), close_price)
                if is_long
                else min(float(previous_best), close_price)
            )

        tracking["best_close"] = best_close

        if not tracking["active"]:
            activation_price = entry_price * (
                1 + config.activation_pct if is_long else 1 - config.activation_pct
            )

            activated = (
                close_price >= activation_price
                if is_long
                else close_price <= activation_price
            )
            if not activated:
                return

            tracking["active"] = True

        distance = entry_price * config.pct_from_high
        candidate_stop = best_close - distance if is_long else best_close + distance
        previous_stop = tracking["stop_price"]

        if previous_stop is None:
            stop_price = candidate_stop
        else:
            stop_price = (
                max(float(previous_stop), candidate_stop)
                if is_long
                else min(float(previous_stop), candidate_stop)
            )

        tracking["stop_price"] = stop_price

        triggered = close_price <= stop_price if is_long else close_price >= stop_price
        if triggered:
            tracking["triggered"] = True
            tracking["trigger_time"] = close_time
