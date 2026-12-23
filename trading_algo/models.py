from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Mode(str, Enum):
    BACKTEST = "backtest"
    MOCK = "mock"
    LIVE = "live"


class MarketType(str, Enum):
    SPOT = "spot"
    MARGIN = "margin"
    USDM_FUTURES = "usdm_futures"
    COINM_FUTURES = "coinm_futures"
    OPTIONS = "options"


class PositionSide(str, Enum):
    LONG = "long"
    SHORT = "short"


class Signal(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


class ActionKind(str, Enum):
    ENTER_LONG = "enter_long"
    ENTER_SHORT = "enter_short"
    EXIT_LONG = "exit_long"
    EXIT_SHORT = "exit_short"
    IGNORE = "ignore"


class SizeMode(str, Enum):
    BASE_QTY = "base_qty"
    PCT_BALANCE = "pct_balance"
    QUOTE_VALUE = "quote_value"


@dataclass
class SymbolRules:
    symbol: str
    base_asset: str
    quote_asset: str
    step_size: float
    min_qty: float
    min_notional: float
    tick_size: float = 0.0


@dataclass
class Position:
    side: PositionSide
    qty: float
    entry_price: float
    entry_time: int
    symbol: str
    market_type: MarketType
    mark_price: float | None = None
    unrealized_pnl: float | None = None
    liquidation_price: float | None = None
    observed_at_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side.value,
            "qty": self.qty,
            "entry_price": self.entry_price,
            "entry_time": self.entry_time,
            "symbol": self.symbol,
            "market_type": self.market_type.value,
            "mark_price": self.mark_price,
            "unrealized_pnl": self.unrealized_pnl,
            "liquidation_price": self.liquidation_price,
            "observed_at_ms": self.observed_at_ms,
        }

    @staticmethod
    def from_dict(data: dict[str, Any] | None) -> Position | None:
        if not data:
            return None

        return Position(
            side=PositionSide(data["side"]),
            qty=float(data["qty"]),
            entry_price=float(data["entry_price"]),
            entry_time=int(data["entry_time"]),
            symbol=data["symbol"],
            market_type=MarketType(data["market_type"]),
            mark_price=(
                float(data["mark_price"])
                if data.get("mark_price") is not None
                else None
            ),
            unrealized_pnl=(
                float(data["unrealized_pnl"])
                if data.get("unrealized_pnl") is not None
                else None
            ),
            liquidation_price=(
                float(data["liquidation_price"])
                if data.get("liquidation_price") is not None
                else None
            ),
            observed_at_ms=(
                int(data["observed_at_ms"])
                if data.get("observed_at_ms") is not None
                else None
            ),
        )


@dataclass
class SizingSpec:
    mode: SizeMode
    value: float

    def fraction(self) -> float:
        """Interpret pct_balance values above 1 as percentages; 1 means 100%."""
        if self.mode != SizeMode.PCT_BALANCE:
            raise ValueError("fraction() only valid for pct_balance sizing")
        return self.value / 100.0 if self.value > 1.0 else self.value


@dataclass
class StrategyAction:
    kind: ActionKind
    reason: str
    signal: Signal
    timestamp: int
    close_price: float
    momentum: float | None
    buy_level: float | None
    sell_level: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "reason": self.reason,
            "signal": self.signal.value,
            "timestamp": self.timestamp,
            "close_price": self.close_price,
            "momentum": self.momentum,
            "buy_level": self.buy_level,
            "sell_level": self.sell_level,
        }


@dataclass
class StrategyDecision:
    signal: Signal
    actions: list[StrategyAction]
    momentum: float | None
    buy_level: float | None
    sell_level: float | None
