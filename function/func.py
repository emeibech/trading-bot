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
from .trading_algo.models import MarketType, Mode, SizeMode, SizingSpec
from .trading_algo.storage.session_store import SessionStore
from .trading_algo.strategies.sqzmom_lb_reversal import SqzMomLbReversalStrategy

logger = logging.getLogger(__name__)

MARKET_TYPE = MarketType.USDM_FUTURES
SYMBOL = "ETHUSDT"
INTERVAL = "15m"
LEVERAGE = 10
SIZING = SizingSpec(mode=SizeMode.BASE_QTY, value=0.3)

SESSION_MANAGER = ActiveTradingSessionManager()


def new():
    return Function()


class Function:
    def __init__(self):
        self.config = AppConfig.from_env()

    async def handle(self, scope, receive, send):
        mode = self._request_mode(scope)

        try:
            status, payload = await self._dispatch(mode)
            await self._send_json(send, status, payload)
        except ValueError as exc:
            await self._send_json(send, 400, {"error": str(exc)})
        except Exception:
            logger.exception("Request failed for mode=%s", mode)
            await self._send_json(send, 500, {"error": "internal server error"})

    async def _dispatch(self, mode: str) -> tuple[int, dict]:
        if mode == "mock":
            return await asyncio.to_thread(start_trade_session, self.config, Mode.MOCK)
        if mode == "live":
            return await asyncio.to_thread(start_trade_session, self.config, Mode.LIVE)
        if mode == "cancel":
            return await asyncio.to_thread(cancel_trade_session)
        if mode == "backtest":
            result = await asyncio.to_thread(run_backtest, self.config)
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


def build_strategy() -> SqzMomLbReversalStrategy:
    return SqzMomLbReversalStrategy(
        stop_loss_pct=0.045,
        take_profit_pct=0.0,
        retrace_frac=0.17,
    )


def build_trade_orchestrator(config: AppConfig, mode: Mode) -> TradeOrchestrator:
    strategy = build_strategy()
    adapter = build_binance_adapter(MARKET_TYPE, config)

    return TradeOrchestrator(
        config=config,
        mode=mode,
        market_type=MARKET_TYPE,
        symbol=SYMBOL,
        interval=INTERVAL,
        strategy=strategy,
        sizing=SIZING,
        adapter=adapter,
        leverage=LEVERAGE,
    )


def start_trade_session(config: AppConfig, mode: Mode) -> tuple[int, dict]:
    return SESSION_MANAGER.start(
        mode=mode,
        orchestrator_factory=lambda: build_trade_orchestrator(config, mode),
    )


def cancel_trade_session() -> tuple[int, dict]:
    return SESSION_MANAGER.cancel()


def run_backtest(config: AppConfig) -> dict:
    strategy = build_strategy()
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
        sizing=SIZING,
        start_date="2026-08-01",
        end_date="2026-09-28",
        leverage=LEVERAGE,
    )
    return {
        "summary": {
            k: v for k, v in summary.items() if k not in {"trades", "equity_curve"}
        },
        "session": str(session.session_file()),
    }
