from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import parse_qs

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from starlette.requests import ClientDisconnect

from .backtesting.backtester import Backtester
from .backtesting.date_range import BacktestDateRange
from .config import AppConfig
from .exchange.base import ExchangeAdapter
from .exchange.binance import build_binance_adapter
from .execution.orchestrator import TradeOrchestrator
from .execution.session_manager import ActiveTradingSessionManager
from .models import Mode
from .runtime_options import RunOptions, parse_run_options
from .storage.session_store import SessionStore

logger = logging.getLogger(__name__)

SESSION_MANAGER = ActiveTradingSessionManager()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    global SESSION_MANAGER

    logger.info("Service starting")
    app.state.config = AppConfig.from_env()
    SESSION_MANAGER = ActiveTradingSessionManager(
        max_active_sessions=app.state.config.max_active_trading_sessions,
    )

    try:
        yield
    finally:
        logger.info("Service stopped")


app = FastAPI(
    title="Trading Bot",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    redirect_slashes=False,
)


@app.post("/")
async def handle(request: Request) -> Response:
    mode = _request_mode(request.scope)

    try:
        if mode == "cancel":
            # Cancellation intentionally ignores the request body.
            symbol = request.query_params.get("symbol")
            if symbol is not None:
                symbol = symbol.strip().upper()
                if not symbol:
                    raise ValueError("symbol must be a non-empty string")

            status, payload = await asyncio.to_thread(
                cancel_trade_session,
                symbol,
            )
        else:
            body = await _read_json_body(request)
            options = parse_run_options(body)
            status, payload = await _dispatch(
                request.app.state.config,
                mode,
                options,
            )

        return _json_response(status, payload)
    except ValueError as exc:
        return _json_response(400, {"error": str(exc)})
    except Exception:
        logger.exception("Request failed for mode=%s", mode)
        return _json_response(500, {"error": "internal server error"})


@app.get("/session", response_class=HTMLResponse)
async def session_dashboard(
    bg: Literal["dark", "light"] | None = None,
) -> HTMLResponse:
    content = await asyncio.to_thread(
        SESSION_MANAGER.render_dashboard_html,
        bg=bg,
    )

    return HTMLResponse(
        content=content,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            ),
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )


async def _dispatch(
    config: AppConfig,
    mode: str,
    options: RunOptions,
) -> tuple[int, dict]:
    if options.binance_credentials is not None and mode != "live":
        raise ValueError("binance_credentials is only supported in live mode")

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


def _request_mode(scope: dict[str, Any]) -> str:
    query = parse_qs(scope.get("query_string", b"").decode("utf-8"))
    return (query.get("mode", ["mock"])[0] or "mock").strip().lower()


async def _read_json_body(request: Request) -> dict:
    try:
        body = await request.body()
    except ClientDisconnect as exc:
        raise ValueError(
            "client disconnected before request body was received"
        ) from exc

    if not body:
        return {}

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("request body must be valid UTF-8 JSON") from exc

    # Preserve the original TypeError-to-500 behavior.
    if not isinstance(payload, dict):
        raise TypeError("request body must be a JSON object")

    return payload


def _json_response(status: int, payload: dict) -> Response:
    # Preserve string conversion for dates, paths, and other custom values.
    body = json.dumps(payload, default=str).encode("utf-8")

    return Response(
        content=body,
        status_code=status,
        media_type="application/json",
    )


def build_trade_orchestrator(
    config: AppConfig,
    mode: Mode,
    options: RunOptions,
) -> TradeOrchestrator:
    credentials = options.binance_credentials

    if credentials is not None:
        if mode != Mode.LIVE:
            raise ValueError("binance_credentials is only supported in live mode")

        # Never mutate the application configuration or combine credentials
        # from different sources.
        config = replace(
            config,
            binance_api_key=credentials.api_key,
            binance_api_secret=credentials.api_secret,
        )

    if mode == Mode.LIVE and (
        not isinstance(config.binance_api_key, str)
        or not config.binance_api_key.strip()
        or not isinstance(config.binance_api_secret, str)
        or not config.binance_api_secret.strip()
    ):
        raise ValueError(
            "live trading requires a Binance API key and secret; "
            "provide binance_credentials or configure both environment variables"
        )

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
        entry_offset=options.entry_offset,
        trailing_stop_loss=options.trailing_stop_loss,
    )


def start_trade_session(
    config: AppConfig,
    mode: Mode,
    options: RunOptions,
) -> tuple[int, dict]:
    return SESSION_MANAGER.start(
        mode=mode,
        symbol=options.symbol,
        orchestrator_factory=lambda: build_trade_orchestrator(
            config,
            mode,
            options,
        ),
    )


def cancel_trade_session(symbol: str | None = None) -> tuple[int, dict]:
    return SESSION_MANAGER.cancel(symbol=symbol)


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
        # Override only dates, preserving balance and fee settings for each run.
        slice_args = {
            **options.backtester_args,
            **date_slice.backtester_args(),
        }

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
        initial_balance=backtester_args.get("initial_balance"),
        fee_bps=backtester_args.get("fee_bps"),
        leverage=options.leverage,
        entry_offset=options.entry_offset,
        trailing_stop_loss=options.trailing_stop_loss,
    )

    return {
        "symbol": options.symbol,
        "leverage": options.leverage,
        "entry_offset": options.entry_offset,
        "trailing_stop_loss": (
            options.trailing_stop_loss.to_dict() if options.trailing_stop_loss else None
        ),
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
