from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..models import SymbolRules


class ExchangeAdapter(ABC):
    @property
    @abstractmethod
    def base_url(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def klines_path(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_symbol_rules(self, symbol: str) -> SymbolRules:
        raise NotImplementedError

    @abstractmethod
    def get_quote_balance(self, quote_asset: str) -> float:
        raise NotImplementedError

    @abstractmethod
    def place_market_order(
        self, symbol: str, side: str, quantity: float, reduce_only: bool = False
    ) -> dict:
        raise NotImplementedError

    @abstractmethod
    def set_leverage(self, symbol: str, leverage: int) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_last_price(self, symbol: str) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_klines(
        self,
        symbol: str,
        interval: str,
        start_time: int | None = None,
        end_time: int | None = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_recent_closed_klines(
        self, symbol: str, interval: str, lookback: int = 500
    ) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_historical_klines(
        self,
        symbol: str,
        interval: str,
        start_time: int | None = None,
        end_time: int | None = None,
        page_limit: int = 1000,
        pause_seconds: float = 0.05,
    ) -> pd.DataFrame:
        raise NotImplementedError
