from __future__ import annotations

from typing import Any


class RecoverableExchangeError(RuntimeError):
    """A transient exchange failure after the request retry budget is exhausted."""


class OrderSubmissionUncertain(RuntimeError):
    """
    An order submission may have succeeded.

    Do not replay the submission without reconciling its exchange state.
    """


class BinanceAPIError(RuntimeError):
    """A definitive Binance API rejection with its structured error payload."""

    def __init__(
        self,
        *,
        method: str,
        path: str,
        status: int,
        payload: Any,
    ) -> None:
        self.status = status
        self.payload = payload
        self.code = payload.get("code") if isinstance(payload, dict) else None

        super().__init__(
            f"Binance request failed: {method} {path} status={status} payload={payload}"
        )
