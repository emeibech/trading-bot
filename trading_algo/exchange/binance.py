from __future__ import annotations

import hashlib
import hmac
import logging
import time
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from ..config import AppConfig
from ..models import MarketType, Position, PositionSide, SymbolRules
from ..utils import interval_to_ms, normalize_interval, now_ms, safe_float
from .base import ExchangeAdapter
from .errors import (
    BinanceAPIError,
    OrderLookupUncertain,
    OrderSubmissionUncertain,
    RecoverableExchangeError,
)

logger = logging.getLogger(__name__)


_EPSILON = 1e-12
_ORDER_LOOKUP_ATTEMPTS = 4
_ORDER_LOOKUP_RETRY_SECONDS = 0.5


class BinanceRestAdapter(ExchangeAdapter):
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.session = requests.Session()
        self._symbol_rules_cache: dict[str, SymbolRules] = {}

    @property
    def base_url(self) -> str:
        raise NotImplementedError

    @property
    def klines_path(self) -> str:
        raise NotImplementedError

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        signed: bool = False,
        max_retries: int | None = None,
    ) -> Any:
        try:
            return self._request_with_retries(
                method,
                path,
                params=params,
                signed=signed,
                max_retries=max_retries,
            )
        except BinanceAPIError as exc:
            if not signed or exc.code != -1021:
                raise

        # A timestamp rejection is distinct from an uncertain submission.
        # Only this explicit response permits clock correction and replay here.
        self._synchronize_server_time()

        try:
            return self._request_with_retries(
                method,
                path,
                params=params,
                signed=signed,
                max_retries=max_retries,
            )
        except BinanceAPIError as exc:
            if exc.code != -1021:
                raise

            raise RecoverableExchangeError(
                "Binance rejected the request timestamp after clock "
                "synchronization; check host clock synchronization "
                "and request latency"
            ) from exc

    def _synchronize_server_time(self) -> None:
        # The currently supported adapters use /api/v3/time for Spot and
        # /fapi/v1/time for USD-M Futures. Use the same host/environment.
        time_path = self.klines_path.rsplit("/", 1)[0] + "/time"

        started_ms = now_ms()
        payload = self._request_with_retries(
            "GET",
            time_path,
            signed=False,
        )
        finished_ms = now_ms()

        try:
            server_time_ms = int(payload["serverTime"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise RecoverableExchangeError(
                "Binance server-time response is invalid"
            ) from exc

        if server_time_ms <= 0 or finished_ms < started_ms:
            raise RecoverableExchangeError(
                "Cannot synchronize Binance time: invalid server time "
                "or local clock changed during synchronization"
            )

        # Estimate the local timestamp corresponding to the server response,
        # compensating for approximately half the round-trip duration.
        local_midpoint_ms = (started_ms + finished_ms) // 2
        self._server_time_offset_ms = server_time_ms - local_midpoint_ms

        logger.warning(
            "Binance clock synchronized offset_ms=%s round_trip_ms=%s",
            self._server_time_offset_ms,
            finished_ms - started_ms,
        )

    def _request_with_retries(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        signed: bool = False,
        max_retries: int | None = None,
    ) -> Any:
        method = method.upper()
        params = {
            key: value for key, value in (params or {}).items() if value is not None
        }

        retry_budget = (
            self.config.exchange_req_max_retries if max_retries is None else max_retries
        )
        if (
            isinstance(retry_budget, bool)
            or not isinstance(retry_budget, int)
            or retry_budget < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")

        attempts = retry_budget + 1
        creates_order = method == "POST" and path.endswith("/order")

        headers = {}
        if self.config.binance_api_key:
            headers["X-MBX-APIKEY"] = self.config.binance_api_key

        last_error: Exception | None = None

        for attempt in range(attempts):
            request_params = dict(params)

            if signed:
                request_params["timestamp"] = now_ms() + getattr(
                    self, "_server_time_offset_ms", 0
                )
                query = urlencode(request_params, doseq=True)
                request_params["signature"] = hmac.new(
                    self.config.binance_api_secret.encode(),
                    query.encode(),
                    hashlib.sha256,
                ).hexdigest()

            retry_delay = min(2**attempt, 10)

            try:
                response = self.session.request(
                    method=method,
                    url=f"{self.base_url}{path}",
                    params=request_params if method == "GET" else None,
                    data=request_params if method != "GET" else None,
                    headers=headers,
                    timeout=self.config.request_timeout_seconds,
                )
            except requests.exceptions.SSLError:
                # Certificate/configuration failures are not transient outages.
                raise
            except requests.exceptions.ConnectTimeout as exc:
                # No connection was established, so submission can be retried.
                last_error = exc
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as exc:
                if creates_order:
                    raise OrderSubmissionUncertain(
                        f"Connection failed during {method} {path}; "
                        "order execution status is unknown. "
                        "Verify Binance orders and positions before resuming."
                    ) from exc

                last_error = exc
            else:
                try:
                    payload = response.json()
                except ValueError as exc:
                    if response.status_code < 400:
                        if creates_order:
                            raise OrderSubmissionUncertain(
                                f"Invalid response from {method} {path}; "
                                "order execution status is unknown."
                            ) from exc

                        if method != "GET":
                            raise RuntimeError(
                                f"Invalid JSON response from {method} {path}"
                            ) from exc

                        last_error = exc
                        payload = None
                    else:
                        payload = {"text": response.text}

                if response.status_code < 400:
                    if payload is not None:
                        return payload
                else:
                    api_error = BinanceAPIError(
                        method=method,
                        path=path,
                        status=response.status_code,
                        payload=payload,
                    )

                    error_message = (
                        str(payload.get("msg", "")) if isinstance(payload, dict) else ""
                    )

                    definitive_temporary_failure = (
                        api_error.code == -1008
                        or error_message
                        in {
                            "Service Unavailable.",
                            (
                                "Internal error; unable to process your request. "
                                "Please try again."
                            ),
                        }
                    )

                    transient = (
                        response.status_code in {408, 429}
                        or 500 <= response.status_code < 600
                        or api_error.code in {-1001, -1007, -1008}
                    )

                    if not transient:
                        raise api_error

                    if (
                        creates_order
                        and response.status_code != 429
                        and not definitive_temporary_failure
                    ):
                        raise OrderSubmissionUncertain(
                            f"{api_error}; order execution status is unknown. "
                            "Verify Binance orders and positions before resuming."
                        ) from api_error

                    last_error = api_error

                    if response.status_code == 429:
                        try:
                            retry_after = float(
                                response.headers.get("Retry-After", "2")
                            )
                        except ValueError:
                            retry_after = 2.0
                        retry_delay = max(retry_delay, retry_after)

            if attempt + 1 < attempts:
                logger.warning(
                    "Exchange request failed; retrying method=%s path=%s "
                    "attempt=%s/%s delay_seconds=%s error=%s",
                    method,
                    path,
                    attempt + 1,
                    attempts,
                    retry_delay,
                    last_error,
                )
                time.sleep(retry_delay)

        raise RecoverableExchangeError(
            f"Exchange request exhausted {attempts} attempts: "
            f"{method} {path}; last_error={last_error}"
        ) from last_error

    def get_last_price(self, symbol: str) -> float:
        df = self.get_klines(symbol=symbol, interval="1m", limit=1)
        if df.empty:
            raise RuntimeError(f"No market price available for {symbol}")
        return float(df.iloc[-1]["close"])

    def get_book_ticker(self, symbol: str) -> dict[str, float]:
        payload = self._request(
            "GET",
            self.book_ticker_path,
            params={"symbol": symbol},
            signed=False,
        )
        return {
            "bid_price": float(payload["bidPrice"]),
            "ask_price": float(payload["askPrice"]),
        }

    @property
    def book_ticker_path(self) -> str:
        raise NotImplementedError

    def get_klines(
        self,
        symbol: str,
        interval: str,
        start_time: int | None = None,
        end_time: int | None = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        payload = self._request(
            "GET",
            self.klines_path,
            params={
                "symbol": symbol,
                "interval": normalize_interval(interval),
                "startTime": start_time,
                "endTime": end_time,
                "limit": limit,
            },
            signed=False,
        )

        cols = [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "num_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "ignore",
        ]
        df = pd.DataFrame(payload, columns=cols)
        if df.empty:
            return df

        numeric = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_asset_volume",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
        for c in numeric:
            df[c] = df[c].astype(float)

        int_cols = ["open_time", "close_time", "num_trades"]
        for c in int_cols:
            df[c] = df[c].astype(np.int64)

        return df

    def get_recent_closed_klines(
        self,
        symbol: str,
        interval: str,
        lookback: int = 500,
    ) -> pd.DataFrame:
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
            raise ValueError("lookback must be a positive integer")

        interval = normalize_interval(interval)
        cutoff = now_ms() - 1

        if lookback < 1000:
            # One additional candle allows for the currently forming candle.
            df = self.get_klines(
                symbol=symbol,
                interval=interval,
                end_time=cutoff,
                limit=lookback + 1,
            )
        else:
            step_ms = interval_to_ms(interval)
            if step_ms <= 0:
                raise ValueError("interval must have a positive duration")

            current_open = (cutoff // step_ms) * step_ms
            start_time = max(0, current_open - lookback * step_ms)

            df = self.get_historical_klines(
                symbol=symbol,
                interval=interval,
                start_time=start_time,
                end_time=cutoff,
                page_limit=1000,
            )

        if df.empty:
            return df

        return (
            df.loc[df["close_time"] <= cutoff]
            .sort_values("open_time")
            .tail(lookback)
            .reset_index(drop=True)
        )

    def get_earliest_timestamp(self, symbol: str, interval: str) -> int:
        df = self.get_klines(symbol=symbol, interval=interval, start_time=0, limit=1)
        if df.empty:
            raise RuntimeError(f"No historical data for {symbol}")
        return int(df.iloc[0]["open_time"])

    def get_historical_klines(
        self,
        symbol: str,
        interval: str,
        start_time: int | None = None,
        end_time: int | None = None,
        page_limit: int = 1000,
        pause_seconds: float = 0.05,
    ) -> pd.DataFrame:
        interval = normalize_interval(interval)
        start = (
            start_time
            if start_time is not None
            else self.get_earliest_timestamp(symbol, interval)
        )

        # Snapshot availability once so pagination cannot include a candle that
        # closes during this fetch.
        available_end = now_ms() - 1
        end = available_end if end_time is None else min(end_time, available_end)
        step_ms = interval_to_ms(interval)
        if step_ms <= 0:
            raise ValueError("interval must have a positive duration")

        parts: list[pd.DataFrame] = []
        cursor = start

        while cursor <= end:
            batch = self.get_klines(
                symbol=symbol,
                interval=interval,
                start_time=cursor,
                end_time=end,
                limit=page_limit,
            )
            if batch.empty:
                break

            parts.append(batch)
            last_open = int(batch.iloc[-1]["open_time"])
            next_cursor = last_open + step_ms

            if next_cursor <= cursor:
                break

            cursor = next_cursor

            if len(batch) < page_limit:
                break

            time.sleep(pause_seconds)

        if not parts:
            return pd.DataFrame()

        out = pd.concat(parts, ignore_index=True)
        out = (
            out.drop_duplicates(subset=["open_time"])
            .sort_values("open_time")
            .reset_index(drop=True)
        )

        return out.loc[out["close_time"] <= end].reset_index(drop=True)

    @staticmethod
    def _extract_symbol_rules(
        symbol: str,
        base_asset: str,
        quote_asset: str,
        filters: list[dict[str, Any]],
    ) -> SymbolRules:
        by_type = {item["filterType"]: item for item in filters}
        lot = by_type.get("LOT_SIZE", {})
        price_filter = by_type.get("PRICE_FILTER", {})
        notional = by_type.get("NOTIONAL") or by_type.get("MIN_NOTIONAL", {})

        return SymbolRules(
            symbol=symbol,
            base_asset=base_asset,
            quote_asset=quote_asset,
            step_size=float(lot.get("stepSize", 0)),
            min_qty=float(lot.get("minQty", 0)),
            # Futures MIN_NOTIONAL uses "notional".
            min_notional=float(
                notional.get("minNotional", notional.get("notional", 0))
            ),
            tick_size=float(price_filter.get("tickSize", 0)),
        )

    @staticmethod
    def parse_fill_price(
        order_response: dict[str, Any], fallback_price: float
    ) -> float:
        fills = order_response.get("fills") or []
        if fills:
            qty_sum = sum(float(f["qty"]) for f in fills)
            if qty_sum > 0:
                total = sum(float(f["qty"]) * float(f["price"]) for f in fills)
                return total / qty_sum

        avg_price = order_response.get("avgPrice")
        executed_qty = order_response.get("executedQty")
        cumm_quote = order_response.get("cummulativeQuoteQty") or order_response.get(
            "cumQuote"
        )
        if avg_price and float(avg_price) > 0:
            return float(avg_price)
        if executed_qty and cumm_quote and float(executed_qty) > 0:
            return float(cumm_quote) / float(executed_qty)
        return fallback_price

    @staticmethod
    def is_post_only_reject(exc: Exception) -> bool:
        message = str(exc)
        return "payload={'code': -5022" in message or '"code": -5022' in message

    def _query_order(
        self,
        path: str,
        symbol: str,
        order_id: int,
    ) -> dict[str, Any]:
        """
        Retry only a failed lookup, never the original order submission.

        Persistent -2013 responses leave execution unresolved. They are not
        interpreted as cancellation, rejection, or zero fills.
        """
        if isinstance(order_id, bool) or not isinstance(order_id, int) or order_id <= 0:
            raise ValueError("order_id must be a positive integer")

        last_error: BinanceAPIError | None = None

        for attempt in range(1, _ORDER_LOOKUP_ATTEMPTS + 1):
            try:
                response = self._request(
                    "GET",
                    path,
                    params={
                        "symbol": symbol,
                        "orderId": order_id,
                    },
                    signed=True,
                )
            except BinanceAPIError as exc:
                if exc.code != -2013:
                    raise

                last_error = exc

                logger.warning(
                    "Order lookup returned -2013 "
                    "base_url=%s path=%s symbol=%s order_id=%s attempt=%s/%s",
                    self.base_url,
                    path,
                    symbol,
                    order_id,
                    attempt,
                    _ORDER_LOOKUP_ATTEMPTS,
                )

                if attempt < _ORDER_LOOKUP_ATTEMPTS:
                    time.sleep(_ORDER_LOOKUP_RETRY_SECONDS)
                continue

            if not isinstance(response, dict):
                raise OrderLookupUncertain(
                    symbol=symbol,
                    order_id=order_id,
                    attempts=attempt,
                    details="query returned a non-object response",
                )

            if response.get("symbol") != symbol or str(response.get("orderId")) != str(
                order_id
            ):
                raise OrderLookupUncertain(
                    symbol=symbol,
                    order_id=order_id,
                    attempts=attempt,
                    details=(
                        "query response did not match the requested symbol/order ID; "
                        f"response_symbol={response.get('symbol')} "
                        f"response_order_id={response.get('orderId')}"
                    ),
                )

            return response

        raise OrderLookupUncertain(
            symbol=symbol,
            order_id=order_id,
            attempts=_ORDER_LOOKUP_ATTEMPTS,
            details=str(last_error),
        ) from last_error


class BinanceSpotAdapter(BinanceRestAdapter):
    @property
    def base_url(self) -> str:
        return (
            "https://testnet.binance.vision"
            if self.config.testnet
            else "https://api.binance.com"
        )

    @property
    def klines_path(self) -> str:
        return "/api/v3/klines"

    @property
    def book_ticker_path(self) -> str:
        return "/api/v3/ticker/bookTicker"

    def get_symbol_rules(self, symbol: str) -> SymbolRules:
        if symbol in self._symbol_rules_cache:
            return self._symbol_rules_cache[symbol]

        payload = self._request(
            "GET", "/api/v3/exchangeInfo", params={"symbol": symbol}
        )
        s = payload["symbols"][0]
        rules = self._extract_symbol_rules(
            s["symbol"], s["baseAsset"], s["quoteAsset"], s["filters"]
        )
        self._symbol_rules_cache[symbol] = rules
        return rules

    def get_quote_balance(self, quote_asset: str) -> float:
        payload = self._request("GET", "/api/v3/account", signed=True)
        for row in payload["balances"]:
            if row["asset"] == quote_asset:
                return float(row["free"])
        return 0.0

    def get_position(self, symbol: str) -> Position | None:
        return None

    def place_market_order(
        self, symbol: str, side: str, quantity: float, reduce_only: bool = False
    ) -> dict:
        return self._request(
            "POST",
            "/api/v3/order",
            params={
                "symbol": symbol,
                "side": side.upper(),
                "type": "MARKET",
                "quantity": quantity,
                "newOrderRespType": "FULL",
            },
            signed=True,
        )

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        reduce_only: bool = False,
        post_only: bool = True,
    ) -> dict:
        params = {
            "symbol": symbol,
            "side": side.upper(),
            "quantity": quantity,
            "price": price,
            "newOrderRespType": "FULL",
        }
        if post_only:
            params["type"] = "LIMIT_MAKER"
        else:
            params["type"] = "LIMIT"
            params["timeInForce"] = "GTC"
        return self._request("POST", "/api/v3/order", params=params, signed=True)

    def get_order(self, symbol: str, order_id: int) -> dict:
        return self._query_order("/api/v3/order", symbol, order_id)

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        return self._request(
            "DELETE",
            "/api/v3/order",
            params={"symbol": symbol, "orderId": int(order_id)},
            signed=True,
        )

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        raise NotImplementedError("Leverage is not supported for spot")

    def get_open_orders(self, symbol: str) -> list[dict]:
        payload = self._request(
            "GET",
            "/api/v3/openOrders",
            params={"symbol": symbol},
            signed=True,
        )
        return payload if isinstance(payload, list) else []

    def cancel_open_orders(self, symbol: str) -> list[dict]:
        orders = self.get_open_orders(symbol)
        cancelled: list[dict] = []
        for order in orders:
            cancelled.append(self.cancel_order(symbol, int(order["orderId"])))
        return cancelled


class BinanceUsdmFuturesAdapter(BinanceRestAdapter):
    @property
    def base_url(self) -> str:
        return (
            "https://testnet.binancefuture.com"
            if self.config.testnet
            else "https://fapi.binance.com"
        )

    @property
    def klines_path(self) -> str:
        return "/fapi/v1/klines"

    @property
    def book_ticker_path(self) -> str:
        return "/fapi/v1/ticker/bookTicker"

    def get_symbol_rules(self, symbol: str) -> SymbolRules:
        if symbol in self._symbol_rules_cache:
            return self._symbol_rules_cache[symbol]

        payload = self._request("GET", "/fapi/v1/exchangeInfo")
        s = next(x for x in payload["symbols"] if x["symbol"] == symbol)
        rules = self._extract_symbol_rules(
            s["symbol"], s["baseAsset"], s["quoteAsset"], s["filters"]
        )
        self._symbol_rules_cache[symbol] = rules
        return rules

    def get_quote_balance(self, quote_asset: str) -> float:
        payload = self._request("GET", "/fapi/v2/balance", signed=True)
        for row in payload:
            if row["asset"] == quote_asset:
                return float(row["availableBalance"])
        return 0.0

    def get_quote_balances(self, quote_asset: str) -> tuple[float, float | None]:
        account = self._request("GET", "/fapi/v3/account", signed=True)
        for asset in account["assets"]:
            if asset["asset"] == quote_asset:
                available = float(asset["availableBalance"])
                return available, safe_float(asset.get("marginBalance"))
        return 0.0, None

    def get_position(self, symbol: str) -> Position | None:
        payload = self._request(
            "GET",
            "/fapi/v3/positionRisk",
            params={"symbol": symbol},
            signed=True,
        )
        observed_at_ms = now_ms()

        rows = payload if isinstance(payload, list) else [payload]
        rows = [row for row in rows if row.get("symbol") == symbol]

        if any(str(row.get("positionSide", "BOTH")).upper() != "BOTH" for row in rows):
            raise RuntimeError(
                f"Hedge mode is not supported for live trading on {symbol}. "
                "Expected one-way mode with a single BOTH position."
            )

        non_zero_rows = [
            row
            for row in rows
            if abs(float(row.get("positionAmt", 0.0) or 0.0)) > _EPSILON
        ]

        if not non_zero_rows:
            return None

        if len(non_zero_rows) != 1:
            raise RuntimeError(
                f"Expected one live position for {symbol}, got {len(non_zero_rows)}."
            )

        row = non_zero_rows[0]
        position_amt = float(row["positionAmt"])

        return Position(
            side=(PositionSide.LONG if position_amt > 0 else PositionSide.SHORT),
            qty=abs(position_amt),
            entry_price=float(row["entryPrice"]),
            entry_time=int(row.get("updateTime", 0) or observed_at_ms),
            symbol=symbol,
            market_type=MarketType.USDM_FUTURES,
            mark_price=(
                float(row["markPrice"]) if row.get("markPrice") is not None else None
            ),
            unrealized_pnl=(
                float(row["unRealizedProfit"])
                if row.get("unRealizedProfit") is not None
                else None
            ),
            liquidation_price=(
                float(row["liquidationPrice"])
                if row.get("liquidationPrice") is not None
                else None
            ),
            observed_at_ms=observed_at_ms,
        )

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        reduce_only: bool = False,
    ) -> dict:
        params = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "MARKET",
            "quantity": quantity,
            "newOrderRespType": "RESULT",
        }

        if reduce_only:
            params["reduceOnly"] = "true"

        return self._request(
            "POST",
            "/fapi/v1/order",
            params=params,
            signed=True,
        )

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        reduce_only: bool = False,
        post_only: bool = True,
    ) -> dict:
        params = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "LIMIT",
            "quantity": quantity,
            "price": price,
            "timeInForce": "GTX" if post_only else "GTC",
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._request("POST", "/fapi/v1/order", params=params, signed=True)

    def get_order(self, symbol: str, order_id: int) -> dict:
        return self._query_order("/fapi/v1/order", symbol, order_id)

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        return self._request(
            "DELETE",
            "/fapi/v1/order",
            params={"symbol": symbol, "orderId": int(order_id)},
            signed=True,
        )

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        if leverage < 1:
            raise ValueError("leverage must be >= 1")
        return self._request(
            "POST",
            "/fapi/v1/leverage",
            params={
                "symbol": symbol,
                "leverage": int(leverage),
            },
            signed=True,
        )

    def get_open_orders(self, symbol: str) -> list[dict]:
        payload = self._request(
            "GET",
            "/fapi/v1/openOrders",
            params={"symbol": symbol},
            signed=True,
        )
        return payload if isinstance(payload, list) else []

    def cancel_open_orders(self, symbol: str) -> list[dict]:
        payload = self._request(
            "DELETE",
            "/fapi/v1/allOpenOrders",
            params={"symbol": symbol},
            signed=True,
        )
        if isinstance(payload, list):
            return payload
        return [payload]


def build_binance_adapter(
    market_type: MarketType, config: AppConfig
) -> BinanceRestAdapter:
    if market_type == MarketType.SPOT:
        return BinanceSpotAdapter(config)
    if market_type == MarketType.USDM_FUTURES:
        return BinanceUsdmFuturesAdapter(config)
    raise NotImplementedError(f"Market type not implemented yet: {market_type.value}")
