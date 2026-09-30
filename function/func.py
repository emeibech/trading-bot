from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import parse_qs

from .trading_algo.backtesting.backtester import Backtester
from .trading_algo.config import AppConfig
from .trading_algo.exchange.binance import build_binance_adapter
from .trading_algo.execution.orchestrator import TradeOrchestrator
from .trading_algo.execution.session_manager import ActiveTradingSessionManager
from .trading_algo.models import MarketType, Mode
from .trading_algo.runtime_options import RunOptions, parse_run_options
from .trading_algo.storage.session_store import SessionStore

logger = logging.getLogger(__name__)

MARKET_TYPE = MarketType.USDM_FUTURES
SYMBOL = "ETHUSDT"
INTERVAL = "15m"
LEVERAGE = 10

SESSION_MANAGER = ActiveTradingSessionManager()


def new():
    return Function()


class Function:
    def __init__(self):
        self.config = AppConfig.from_env()

    async def handle(self, scope, receive, send):
        mode = self._request_mode(scope)

        try:
            body = await self._read_json_body(receive)
            options = parse_run_options(body)
            status, payload = await self._dispatch(mode, options)
            await self._send_json(send, status, payload)
        except ValueError as exc:
            await self._send_json(send, 400, {"error": str(exc)})
        except Exception:
            logger.exception("Request failed for mode=%s", mode)
            await self._send_json(send, 500, {"error": "internal server error"})

    async def _dispatch(self, mode: str, options: RunOptions) -> tuple[int, dict]:
        if mode == "mock":
            return await asyncio.to_thread(
                start_trade_session,
                self.config,
                Mode.MOCK,
                options,
            )
        if mode == "live":
            return await asyncio.to_thread(
                start_trade_session,
                self.config,
                Mode.LIVE,
                options,
            )
        if mode == "cancel":
            return await asyncio.to_thread(cancel_trade_session)
        if mode == "backtest":
            result = await asyncio.to_thread(run_backtest, self.config, options)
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
            if message["type"] != "http.request":
                continue

            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break

        if not body:
            return {}

        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("request body must be valid JSON") from exc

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
    adapter = build_binance_adapter(MARKET_TYPE, config)

    return TradeOrchestrator(
        config=config,
        mode=mode,
        market_type=MARKET_TYPE,
        symbol=SYMBOL,
        interval=INTERVAL,
        strategy=strategy,
        sizing=options.sizing,
        adapter=adapter,
        leverage=LEVERAGE,
    )


def start_trade_session(
    config: AppConfig,
    mode: Mode,
    options: RunOptions,
) -> tuple[int, dict]:
    return SESSION_MANAGER.start(
        mode=mode,
        orchestrator_factory=lambda: build_trade_orchestrator(config, mode, options),
    )


def cancel_trade_session() -> tuple[int, dict]:
    return SESSION_MANAGER.cancel()


def run_backtest(config: AppConfig, options: RunOptions) -> dict:
    strategy = options.build_strategy()
    session = SessionStore(
        project_dir=config.project_dir,
        mode=Mode.BACKTEST,
        market_type=MARKET_TYPE,
        symbol=SYMBOL,
        interval=INTERVAL,
        strategy_name=strategy.name,
    )
    adapter = build_binance_adapter(MARKET_TYPE, config)

    backtester = Backtester(
        config=config,
        adapter=adapter,
        strategy=strategy,
        market_type=MARKET_TYPE,
        session_store=session,
    )
    summary = backtester.run(
        symbol=SYMBOL,
        interval=INTERVAL,
        sizing=options.sizing,
        start_date=options.backtester_args["start_date"],
        end_date=options.backtester_args["end_date"],
        leverage=LEVERAGE,
    )
    return {
        "summary": {
            k: v for k, v in summary.items() if k not in {"trades", "equity_curve"}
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
        "backtester_args": options.backtester_args,
    }
