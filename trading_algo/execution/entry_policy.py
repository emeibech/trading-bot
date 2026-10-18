from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import isfinite
from typing import Any

from ..models import PositionSide


def validate_entry_offset(value: Any) -> float:
    error = "entry_offset must be a finite number greater than or equal to 0 and less than 1"

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(error)

    try:
        offset = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(error) from exc

    if not isfinite(offset) or not 0 <= offset < 1:
        raise ValueError(error)

    return offset


@dataclass(frozen=True)
class EntryPolicy:
    """Strategy-independent entry pricing. A nonzero offset requires a limit."""

    offset: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "offset", validate_entry_offset(self.offset))

    def limit_price(
        self,
        reference_price: float,
        side: PositionSide,
        tick_size: float,
    ) -> float:
        if not isfinite(reference_price) or reference_price <= 0:
            raise ValueError("entry reference price must be positive and finite")

        if not isfinite(tick_size) or tick_size < 0:
            raise ValueError("tick_size must be finite and non-negative")

        reference = Decimal(str(reference_price))
        offset = Decimal(str(self.offset))
        price = reference * (
            Decimal(1) - offset if side == PositionSide.LONG else Decimal(1) + offset
        )

        if tick_size > 0:
            tick = Decimal(str(tick_size))
            rounding = ROUND_FLOOR if side == PositionSide.LONG else ROUND_CEILING
            price = (price / tick).to_integral_value(rounding=rounding) * tick

        if price <= 0:
            raise ValueError("entry_offset produces a non-positive limit price")

        return float(price)
