from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from ..models import Position, StrategyDecision


class Strategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def warmup_bars(self) -> int:
        raise NotImplementedError

    def lookback_bars(self, interval: str) -> int:
        return max(self.warmup_bars() + 20, 200)

    def diagnostics(self, row: pd.Series) -> dict[str, Any]:
        """
        JSON-serializable observations for the supplied prepared candle.

        Diagnostics describe strategy conditions, not confirmed order execution.
        Implementations must not perform I/O or mutate strategy state.
        """
        return {}

    @abstractmethod
    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def decide(
        self,
        prepared: pd.DataFrame,
        idx: int,
        position: Position | None,
    ) -> StrategyDecision:
        raise NotImplementedError
