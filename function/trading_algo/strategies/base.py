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

    @abstractmethod
    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def decide(
        self, prepared: pd.DataFrame, idx: int, position: Position | None
    ) -> StrategyDecision:
        raise NotImplementedError
