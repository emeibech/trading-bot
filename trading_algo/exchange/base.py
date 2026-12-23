from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..models import Position, SymbolRules


class ExchangeAdapter(ABC):
    """Synchronous market data and trading operations for one market type.

    Candle timestamps and query bounds use Unix milliseconds. A missing
    order acknowledgement does not prove rejection: reconcile uncertain
    submissions rather than repeating them.
    """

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

    def get_quote_balances(self, quote_asset: str) -> tuple[float, float | None]:
        """Return available funds and, for margin accounts, marked equity."""
        return self.get_quote_balance(quote_asset), None

    @abstractmethod
    def get_position(self, symbol: str) -> Position | None:
        raise NotImplementedError

    @abstractmethod
    def place_market_order(
        self, symbol: str, side: str, quantity: float, reduce_only: bool = False
    ) -> dict:
        raise NotImplementedError

    @abstractmethod
    def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        reduce_only: bool = False,
        post_only: bool = True,
    ) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_order(self, symbol: str, order_id: int) -> dict:
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, symbol: str, order_id: int) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_book_ticker(self, symbol: str) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def get_last_price(self, symbol: str) -> float:
        raise NotImplementedError

    @abstractmethod
    def set_leverage(self, symbol: str, leverage: int) -> dict:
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

    @abstractmethod
    def get_open_orders(self, symbol: str) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def cancel_open_orders(self, symbol: str) -> list[dict]:
        raise NotImplementedError
