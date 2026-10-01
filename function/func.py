from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from typing import Any
from urllib.parse import parse_qs

from .trading_algo.backtesting.backtester import Backtester
from .trading_algo.backtesting.date_range import BacktestDateRange
from .trading_algo.config import AppConfig
from .trading_algo.exchange.base import ExchangeAdapter
from .trading_algo.exchange.binance import build_binance_adapter
from .trading_algo.execution.orchestrator import TradeOrchestrator
from .trading_algo.execution.session_manager import ActiveTradingSessionManager
from .trading_algo.models import Mode
from .trading_algo.runtime_options import RunOptions, parse_run_options
from .trading_algo.storage.session_store import SessionStore

logger = logging.getLogger(__name__)

SESSION_MANAGER = ActiveTradingSessionManager()


def new():
    return Function()


class Function:
    def __init__(self):
        self.config = AppConfig.from_env()

    async def handle(self, scope, receive, send):
        mode = self._request_mode(scope)

        try:
            if mode == "cancel":
                status, payload = await asyncio.to_thread(cancel_trade_session)
            else:
                body = await self._read_json_body(receive)
                options = parse_run_options(body)
                status, payload = await self._dispatch(mode, options)

            await self._send_json(send, status, payload)
        except ValueError as exc:
            await self._send_json(send, 400, {"error": str(exc)})
        except Exception:
            logger.exception("Request failed for mode=%s", mode)
            await self._send_json(send, 500, {"error": "internal server error"})

    async def _dispatch(
        self,
        mode: str,
        options: RunOptions,
    ) -> tuple[int, dict]:
        config = self.config

        if options.exchange_req_max_retries is not None:
            config = replace(
                config,
                exchange_req_max_retries=options.exchange_req_max_retries,
            )

        if mode == "mock":
            return await asyncio.to_thread(
                start_trade_session,
                config,
                Mode.MOCK,
                options,
            )

        if mode == "live":
            return await asyncio.to_thread(
                start_trade_session,
                config,
                Mode.LIVE,
                options,
            )

        if mode == "backtest":
            result = await asyncio.to_thread(
                run_backtest,
                config,
                options,
            )
            return 200, {"mode": mode, "result": result}

        raise ValueError("invalid mode; expected one of: mock, live, backtest, cancel")

    def start(self, cfg):
        logger.info("Function starting")
        self.config = AppConfig.from_mapping(cfg)

    def stop(self):
        logger.info("Function stopping")
        SESSION_MANAGER.shutdown()

    def alive(self):
        return True, "Alive"

    def ready(self):
        return True, "Ready"

    @staticmethod
    def _request_mode(scope) -> str:
        query = parse_qs(scope.get("query_string", b"").decode("utf-8"))
        return (query.get("mode", ["mock"])[0] or "mock").strip().lower()

    @staticmethod
    async def _read_json_body(receive) -> dict:
        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                raise ValueError("client disconnected before request body was received")

            if message["type"] != "http.request":
                continue

            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break

        if not body:
            return {}

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body must be valid UTF-8 JSON") from exc

        if not isinstance(payload, dict):
            raise TypeError("request body must be a JSON object")

        return payload

    @staticmethod
    async def _send_json(send, status: int, payload: dict) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")

        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    [b"content-type", b"application/json"],
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body,
            }
        )


def build_trade_orchestrator(
    config: AppConfig,
    mode: Mode,
    options: RunOptions,
) -> TradeOrchestrator:
    strategy = options.build_strategy()
    adapter = build_binance_adapter(options.market_type, config)

    return TradeOrchestrator(
        config=config,
        mode=mode,
        market_type=options.market_type,
        symbol=options.symbol,
        interval=options.interval,
        strategy=strategy,
        sizing=options.sizing,
        adapter=adapter,
        leverage=options.leverage,
    )


def start_trade_session(
    config: AppConfig,
    mode: Mode,
    options: RunOptions,
) -> tuple[int, dict]:
    return SESSION_MANAGER.start(
        mode=mode,
        orchestrator_factory=lambda: build_trade_orchestrator(
            config,
            mode,
            options,
        ),
    )


def cancel_trade_session() -> tuple[int, dict]:
    return SESSION_MANAGER.cancel()


def run_backtest(config: AppConfig, options: RunOptions) -> dict:
    adapter = build_binance_adapter(options.market_type, config)

    if options.backtest_interval is None:
        return _run_backtest_range(
            config=config,
            options=options,
            adapter=adapter,
            backtester_args=options.backtester_args,
        )

    date_range = BacktestDateRange.from_dates(
        options.backtester_args["start_date"],
        options.backtester_args["end_date"],
    )

    runs = []

    for slice_index, date_slice in enumerate(
        date_range.slices(options.backtest_interval),
        start=1,
    ):
        slice_args = date_slice.backtester_args()

        logger.info(
            "Starting backtest slice=%s start=%s end=%s",
            slice_index,
            slice_args["start_date"],
            slice_args["end_date"],
        )

        result = _run_backtest_range(
            config=config,
            options=options,
            adapter=adapter,
            backtester_args=slice_args,
        )
        runs.append(
            {
                "slice_index": slice_index,
                **result,
            }
        )

    return {
        "symbol": options.symbol,
        "leverage": options.leverage,
        "interval": options.interval,
        "market_type": options.market_type.value,
        "backtest_interval": options.backtest_interval.value,
        "backtester_args": options.backtester_args,
        "num_runs": len(runs),
        "runs": runs,
    }


def _run_backtest_range(
    *,
    config: AppConfig,
    options: RunOptions,
    adapter: ExchangeAdapter,
    backtester_args: dict[str, Any],
) -> dict:
    # Only the exchange adapter/cache is shared between slices.
    # Strategy instances, broker state, and session files are independent.
    strategy = options.build_strategy()
    session = SessionStore(
        project_dir=config.project_dir,
        mode=Mode.BACKTEST,
        market_type=options.market_type,
        symbol=options.symbol,
        interval=options.interval,
        strategy_name=strategy.name,
    )

    backtester = Backtester(
        config=config,
        adapter=adapter,
        strategy=strategy,
        market_type=options.market_type,
        session_store=session,
    )
    summary = backtester.run(
        symbol=options.symbol,
        interval=options.interval,
        sizing=options.sizing,
        start_date=backtester_args["start_date"],
        end_date=backtester_args["end_date"],
        leverage=options.leverage,
    )

    return {
        "symbol": options.symbol,
        "leverage": options.leverage,
        "interval": options.interval,
        "market_type": options.market_type.value,
        "summary": {
            key: value
            for key, value in summary.items()
            if key not in {"trades", "equity_curve"}
        },
        "session": str(session.session_file()),
        "strategy": {
            "class": options.strategy_key,
            "name": strategy.name,
        },
        "sizing_spec": {
            "mode": options.sizing.mode.value,
            "value": options.sizing.value,
        },
        "backtester_args": backtester_args,
    }
