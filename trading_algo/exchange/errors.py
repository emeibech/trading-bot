from __future__ import annotations

from typing import Any


class RecoverableExchangeError(RuntimeError):
    """An exchange operation can be attempted again without replaying a submission."""


class OrderSubmissionUncertain(RuntimeError):
    """
    An order submission or its execution could not be confirmed.

    Do not replay the submission until its exchange state is reconciled.
    """


class OrderLookupUncertain(OrderSubmissionUncertain):
    """A known order ID could not be resolved after bounded lookup retries."""

    def __init__(
        self,
        *,
        symbol: str,
        order_id: int,
        attempts: int,
        details: str,
    ) -> None:
        self.symbol = symbol
        self.order_id = order_id
        self.attempts = attempts

        super().__init__(
            f"Order lookup unresolved: symbol={symbol} "
            f"order_id={order_id} attempts={attempts}; {details}"
        )


class BinanceAPIError(RuntimeError):
    """
    A Binance API error with its structured payload.

    A rejected lookup does not establish the execution state of an earlier order.
    """

    def __init__(
        self,
        *,
        method: str,
        path: str,
        status: int,
        payload: Any,
    ) -> None:
        self.method = method
        self.path = path
        self.status = status
        self.payload = payload
        self.code = payload.get("code") if isinstance(payload, dict) else None

        super().__init__(
            f"Binance request failed: {method} {path} status={status} payload={payload}"
        )
