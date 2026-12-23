from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from ..models import Position, StrategyDecision


class Strategy(ABC):
    """Prepare candle history and produce actions without submitting orders.

    Register concrete classes in runtime_options.STRATEGY_REGISTRY to make
    them selectable by name in HTTP requests.
    """

    supports_stop_loss_override: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def warmup_bars(self) -> int:
        """Return the indicator warm-up length, not a guarantee of signal readiness."""
        raise NotImplementedError

    def lookback_bars(self, interval: str) -> int:
        """Return the rolling history size including the decision candle."""
        return max(self.warmup_bars() + 20, 200)

    def diagnostics(self, row: pd.Series) -> dict[str, Any]:
        """
        JSON-serializable observations for a prepared candle.

        Implementations must not perform I/O or mutate strategy state.
        """
        return {}

    @abstractmethod
    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Add indicators without using future rows; backtests prepare the full range."""
        raise NotImplementedError

    @abstractmethod
    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        """Evaluate the closed candle at positional index idx; None means flat."""
        raise NotImplementedError

    def decide_with_stop_loss(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
        *,
        stop_loss_enabled: bool,
    ) -> StrategyDecision:
        """
        Override this hook to support externally managed protective stops.

        Disabling the strategy stop must not disable take-profit or signal
        exits, or generate actions assuming that a suppressed stop executed.
        """
        if not stop_loss_enabled:
            raise ValueError(
                f"strategy {self.name} does not support external stop-loss overrides"
            )

        return self.decide(prepared, idx, position)
