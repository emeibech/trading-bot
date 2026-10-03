from __future__ import annotations

from calendar import monthrange
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum

from ..utils import parse_date_input_to_ms


class BacktestInterval(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    YEARLY = "yearly"


@dataclass(frozen=True)
class BacktestDateRange:
    """
    UTC range with an inclusive start and exclusive end.

    Calendar boundaries are anchored to the original start date.
    For example, monthly slices starting January 31 advance to
    February 28/29, then March 31, without accumulating date drift.
    """

    start: datetime
    end_exclusive: datetime

    @classmethod
    def from_dates(
        cls,
        start_date: object,
        end_date: object,
    ) -> BacktestDateRange:
        try:
            start_ms = parse_date_input_to_ms(
                start_date,
                end_of_day=False,
            )
            end_ms = parse_date_input_to_ms(
                end_date,
                end_of_day=True,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid backtest date range: {exc}") from exc

        if start_ms is None or end_ms is None:
            raise ValueError("backtest date range requires start_date and end_date")

        if start_ms > end_ms:
            raise ValueError("start_date must be less than or equal to end_date")

        try:
            return cls(
                start=datetime.fromtimestamp(start_ms / 1000, tz=UTC),
                end_exclusive=datetime.fromtimestamp(
                    (end_ms + 1) / 1000,
                    tz=UTC,
                ),
            )
        except (ValueError, OverflowError, OSError) as exc:
            raise ValueError("backtest dates are outside the supported range") from exc

    def slices(
        self,
        interval: BacktestInterval,
    ) -> Iterator[BacktestDateRange]:
        slice_start = self.start
        boundary_index = 1

        while slice_start < self.end_exclusive:
            try:
                next_boundary = self._boundary(interval, boundary_index)
            except (ValueError, OverflowError):
                # A boundary beyond the supported calendar cannot precede
                # the valid end of this range.
                next_boundary = self.end_exclusive

            slice_end = min(next_boundary, self.end_exclusive)

            yield BacktestDateRange(
                start=slice_start,
                end_exclusive=slice_end,
            )

            slice_start = slice_end
            boundary_index += 1

    def backtester_args(self) -> dict[str, datetime]:
        # Backtester.run accepts inclusive end times. Passing datetimes
        # also avoids its date-string end-of-day expansion.
        return {
            "start_date": self.start,
            "end_date": self.end_exclusive - timedelta(milliseconds=1),
        }

    def _boundary(
        self,
        interval: BacktestInterval,
        boundary_index: int,
    ) -> datetime:
        if interval == BacktestInterval.DAILY:
            return self.start + timedelta(days=boundary_index)

        if interval == BacktestInterval.WEEKLY:
            return self.start + timedelta(weeks=boundary_index)

        if interval == BacktestInterval.MONTHLY:
            months_to_add = boundary_index
        elif interval == BacktestInterval.YEARLY:
            months_to_add = boundary_index * 12
        else:
            raise ValueError(f"unsupported backtest interval: {interval}")

        month_index = self.start.year * 12 + self.start.month - 1 + months_to_add
        year, zero_based_month = divmod(month_index, 12)
        month = zero_based_month + 1
        day = min(self.start.day, monthrange(year, month)[1])

        return self.start.replace(year=year, month=month, day=day)
