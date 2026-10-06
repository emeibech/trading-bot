from __future__ import annotations

from abc import ABC, abstractmethod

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
        """
        Number of base candles to fetch for a live decision.

        Strategies using calendar periods can override this because their
        history requirements depend on the execution interval.
        """
        return max(self.warmup_bars() + 20, 200)

    @abstractmethod
    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def decide(
        self, prepared: pd.DataFrame, idx: int, position: Position | None
    ) -> StrategyDecision:
        raise NotImplementedError
