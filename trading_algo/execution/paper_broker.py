from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import isfinite
from typing import Any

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
    """Track simulated cash, one position and a pending entry for mock or backtest use."""

    def __init__(
        self,
        market_type: MarketType,
        initial_balance: float,
        fee_bps: float = 0.0,
        position: Position | None = None,
        pending_entry: dict[str, Any] | None = None,
    ) -> None:
        self.market_type = market_type
        self.cash_balance = float(initial_balance)
        self.fee_rate = fee_bps / 10_000.0
        self.position = position
        self.pending_entry = deepcopy(pending_entry)

    @classmethod
    def from_state(
        cls,
        market_type: MarketType,
        balance_quote: float | None,
        fee_bps: float,
        position_dict: dict | None,
        default_initial_balance: float,
        pending_entry: dict[str, Any] | None = None,
    ) -> PaperBroker:
        return cls(
            market_type=market_type,
            initial_balance=(
                balance_quote if balance_quote is not None else default_initial_balance
            ),
            fee_bps=fee_bps,
            position=Position.from_dict(position_dict),
            pending_entry=pending_entry,
        )

    def equity(self, mark_price: float | None = None) -> float:
        """Return marked equity, or cash alone when no mark price is supplied."""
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
        self,
        price: float,
        sizing: SizingSpec,
        rules: SymbolRules,
        leverage: int = 1,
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

    def submit_entry_limit(
        self,
        *,
        symbol: str,
        side: PositionSide,
        qty: float,
        price: float,
        submitted_at: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        if self.position is not None:
            raise ValueError("An open position prevents a pending entry")

        if self.pending_entry is not None:
            raise ValueError("Cancel the previous pending entry before replacing it")

        if not isfinite(qty) or qty <= 0:
            raise ValueError("qty must be positive and finite")

        if not isfinite(price) or price <= 0:
            raise ValueError("limit price must be positive and finite")

        if self.market_type == MarketType.SPOT and side != PositionSide.LONG:
            raise ValueError("Spot paper broker only supports long")

        self.pending_entry = {
            "symbol": symbol,
            "side": side.value,
            "qty": qty,
            "price": price,
            "submitted_at": int(submitted_at),
            "metadata": deepcopy(metadata),
        }
        return deepcopy(self.pending_entry)

    def cancel_pending_entry(self) -> dict[str, Any] | None:
        order = self.pending_entry
        self.pending_entry = None
        return deepcopy(order)

    def fill_pending_entry(
        self,
        candle: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """
        Fill only from candles that begin after submission.

        OHLC data cannot identify intrabar execution time or liquidity. Touches
        are modeled as full fills at the limit, timestamped at candle close.
        Favorable opening gaps fill at the open and use the opening timestamp.
        """
        order = self.pending_entry
        if order is None or self.position is not None:
            return None

        open_time = int(candle["open_time"])
        if open_time <= int(order["submitted_at"]):
            return None

        side = PositionSide(order["side"])
        limit_price = float(order["price"])
        opening_price = float(candle["open"])

        if side == PositionSide.LONG:
            if float(candle["low"]) > limit_price:
                return None
            gap_fill = opening_price <= limit_price
        else:
            if float(candle["high"]) < limit_price:
                return None
            gap_fill = opening_price >= limit_price

        fill_price = opening_price if gap_fill else limit_price
        timestamp = open_time if gap_fill else int(candle["close_time"])

        # Keep the pending order intact if opening the position fails.
        position, fee = self.open_position(
            order["symbol"],
            side,
            float(order["qty"]),
            fill_price,
            timestamp,
        )
        self.pending_entry = None

        return {
            "order": deepcopy(order),
            "position": position.to_dict(),
            "qty": position.qty,
            "entry_price": fill_price,
            "entry_time": timestamp,
            "fee": fee,
        }

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        qty: float,
        price: float,
        timestamp: int,
    ) -> tuple[Position, float]:
        if self.position is not None:
            raise ValueError("An open position already exists")

        if not isfinite(qty) or qty <= 0:
            raise ValueError("qty must be positive and finite")

        if not isfinite(price) or price <= 0:
            raise ValueError("price must be positive and finite")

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

        if self.market_type == MarketType.SPOT:
            self.cash_balance += notional - fee
            realized_pnl = (price - pos.entry_price) * pos.qty - fee
        else:
            if pos.side == PositionSide.LONG:
                realized_pnl = (price - pos.entry_price) * pos.qty - fee
            else:
                realized_pnl = (pos.entry_price - price) * pos.qty - fee

            self.cash_balance += realized_pnl

        self.position = None
        return realized_pnl, fee
