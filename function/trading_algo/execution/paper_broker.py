from __future__ import annotations

from ..models import (
    MarketType,
    Position,
    PositionSide,
    SizeMode,
    SizingSpec,
    SymbolRules,
)
from ..utils import floor_to_step


class PaperBroker:
    def __init__(
        self,
        market_type: MarketType,
        initial_balance: float,
        fee_bps: float = 0.0,
        position: Position | None = None,
    ) -> None:
        self.market_type = market_type
        self.cash_balance = float(initial_balance)
        self.fee_rate = fee_bps / 10_000.0
        self.position = position

    @classmethod
    def from_state(
        cls,
        market_type: MarketType,
        balance_quote: float | None,
        fee_bps: float,
        position_dict: dict | None,
        default_initial_balance: float,
    ) -> PaperBroker:
        return cls(
            market_type=market_type,
            initial_balance=balance_quote
            if balance_quote is not None
            else default_initial_balance,
            fee_bps=fee_bps,
            position=Position.from_dict(position_dict),
        )

    def equity(self, mark_price: float | None = None) -> float:
        if self.position is None or mark_price is None:
            return self.cash_balance

        pos = self.position

        if self.market_type == MarketType.SPOT:
            if pos.side == PositionSide.LONG:
                return self.cash_balance + pos.qty * mark_price
            return self.cash_balance

        if pos.side == PositionSide.LONG:
            return self.cash_balance + (mark_price - pos.entry_price) * pos.qty
        return self.cash_balance + (pos.entry_price - mark_price) * pos.qty

    def size_qty(
        self, price: float, sizing: SizingSpec, rules: SymbolRules, leverage: int = 1
    ) -> float:
        if leverage < 1:
            raise ValueError("leverage must be >= 1")

        if sizing.mode == SizeMode.BASE_QTY:
            qty = sizing.value
        elif sizing.mode == SizeMode.QUOTE_VALUE:
            qty = sizing.value / price
        elif sizing.mode == SizeMode.PCT_BALANCE:
            deployable_quote = self.cash_balance * sizing.fraction()
            if self.market_type != MarketType.SPOT:
                deployable_quote *= leverage
            qty = deployable_quote / price
        else:
            raise ValueError(f"Unsupported size mode: {sizing.mode}")

        return floor_to_step(qty, rules.step_size)

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        qty: float,
        price: float,
        timestamp: int,
    ) -> tuple[Position, float]:
        if qty <= 0:
            raise ValueError("qty must be > 0")

        notional = qty * price
        fee = notional * self.fee_rate

        if self.market_type == MarketType.SPOT:
            if side != PositionSide.LONG:
                raise ValueError("Spot paper broker only supports long")
            total_cost = notional + fee
            if total_cost > self.cash_balance:
                raise ValueError("Insufficient paper cash balance")
            self.cash_balance -= total_cost
        else:
            self.cash_balance -= fee

        self.position = Position(
            side=side,
            qty=qty,
            entry_price=price,
            entry_time=timestamp,
            symbol=symbol,
            market_type=self.market_type,
        )
        return self.position, fee

    def close_position(self, price: float, timestamp: int) -> tuple[float, float]:
        if self.position is None:
            raise ValueError("No open position")

        pos = self.position
        notional = pos.qty * price
        fee = notional * self.fee_rate
        realized_pnl = 0.0

        if self.market_type == MarketType.SPOT:
            proceeds = pos.qty * price
            self.cash_balance += proceeds - fee
            realized_pnl = (price - pos.entry_price) * pos.qty - fee
        else:
            if pos.side == PositionSide.LONG:
                realized_pnl = (price - pos.entry_price) * pos.qty - fee
            else:
                realized_pnl = (pos.entry_price - price) * pos.qty - fee
            self.cash_balance += realized_pnl

        self.position = None
        return realized_pnl, fee
