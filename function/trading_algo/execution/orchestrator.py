from __future__ import annotations

import threading
import time
from typing import Any

import pandas as pd

from ..config import AppConfig
from ..exchange.base import ExchangeAdapter
from ..exchange.errors import BinanceAPIError, RecoverableExchangeError
from ..execution.paper_broker import PaperBroker
from ..models import (
    ActionKind,
    MarketType,
    Mode,
    Position,
    PositionSide,
    Signal,
    SizingSpec,
    StrategyAction,
    StrategyDecision,
)
from ..storage.session_store import SessionStore
from ..strategies.base import Strategy
from ..utils import floor_to_step, normalize_interval, now_ms, utc_now_iso

_EPSILON = 1e-12


class TradeOrchestrator:
    def __init__(
        self,
        config: AppConfig,
        mode: Mode,
        market_type: MarketType,
        symbol: str,
        interval: str,
        strategy: Strategy,
        sizing: SizingSpec,
        adapter: ExchangeAdapter,
        leverage: int = 1,
        session_store: SessionStore | None = None,
    ) -> None:
        self.config = config
        self.mode = mode
        self.market_type = market_type
        self.symbol = symbol
        self.interval = normalize_interval(interval)
        self.strategy = strategy
        self.sizing = sizing
        self.adapter = adapter
        self.leverage = int(leverage)
        self.rules = self.adapter.get_symbol_rules(symbol)
        self._lock = threading.RLock()
        self._stop_requested = threading.Event()
        self._active_limit_order: dict[str, Any] | None = None

        if self.market_type == MarketType.SPOT and self.leverage != 1:
            raise ValueError("leverage only applies to futures")

        self.session = session_store or SessionStore(
            project_dir=config.project_dir,
            mode=mode,
            market_type=market_type,
            symbol=symbol,
            interval=self.interval,
            strategy_name=strategy.name,
        )

        state = self.session.get_state()
        self.position = Position.from_dict(state.get("position"))

        self.paper = None
        if self.mode == Mode.MOCK:
            self.paper = PaperBroker.from_state(
                market_type=market_type,
                balance_quote=state.get("balance_quote"),
                fee_bps=config.fee_bps,
                position_dict=state.get("position"),
                default_initial_balance=config.mock_initial_balance,
            )
            if state.get("balance_quote") is None:
                self.session.update_state(balance_quote=self.paper.cash_balance)

        if self.mode == Mode.LIVE:
            if self.market_type == MarketType.USDM_FUTURES:
                leverage_resp = self.adapter.set_leverage(self.symbol, self.leverage)
                self.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "leverage_configured",
                        "symbol": self.symbol,
                        "market_type": self.market_type.value,
                        "requested_leverage": self.leverage,
                        "exchange_response": leverage_resp,
                    }
                )

            self._sync_live_state_from_exchange(reason="session_start")

    def _prepare_live_reduce_only_exit_locked(self, reason: str) -> None:
        if self.mode != Mode.LIVE:
            return

        cancelled_orders = self.adapter.cancel_open_orders(self.symbol)
        if cancelled_orders:
            self.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "open_orders_cancelled_before_reduce_only_exit",
                    "symbol": self.symbol,
                    "reason": reason,
                    "cancelled_orders": cancelled_orders,
                }
            )

        self._sync_live_state_from_exchange(
            reason=reason,
            event_type="live_state_resynchronized_before_reduce_only_exit",
        )

    def request_stop(self) -> None:
        self._stop_requested.set()

    def session_metadata(self) -> dict[str, Any]:
        with self._lock:
            described = self.session.describe()
            return {
                "session_id": described["session_id"],
                "session": described["session"],
                "created_at": described["created_at"],
                "updated_at": described.get("updated_at"),
                "mode": self.mode.value,
                "market_type": self.market_type.value,
                "symbol": self.symbol,
                "interval": self.interval,
                "strategy_name": self.strategy.name,
                "leverage": self.leverage,
                "state": described["state"],
            }

    def poll_once(self, lookback_bars: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._stop_requested.is_set():
                return self._tick_result(
                    status="stopping",
                    row=None,
                    decision=None,
                    balance=None,
                )

            if self.mode == Mode.LIVE and self._active_limit_order is not None:
                self._cancel_active_limit_order_locked(reason="reconcile_previous_tick")

            lookback = lookback_bars or max(self.strategy.warmup_bars() + 20, 200)
            candles = self.adapter.get_recent_closed_klines(
                self.symbol, self.interval, lookback=lookback
            )
            if candles.empty:
                return self._tick_result(
                    status="no_candles",
                    row=None,
                    decision=None,
                    balance=None,
                )

            prepared = self.strategy.prepare(candles)
            idx = len(prepared) - 1
            row = prepared.iloc[idx]

            if self.mode == Mode.LIVE:
                self._sync_live_state_from_exchange(
                    reason="pre_decision",
                    emit_event=False,
                )

            decision = self.strategy.decide(prepared, idx, self.position)

            last_open_time = int(row["open_time"])
            state = self.session.get_state()
            if state.get("last_processed_open_time") == last_open_time:
                balance = self._current_balance(float(row["close"]))
                return self._tick_result(
                    status="no_new_candle",
                    row=row,
                    decision=decision,
                    balance=balance,
                )

            for action in decision.actions:
                self._execute_action(action, row)

            balance = self._current_balance(float(row["close"]))
            self.session.update_state(
                last_processed_open_time=last_open_time,
                balance_quote=balance,
                position=self.position.to_dict() if self.position else None,
            )

            self.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "candle_processed",
                    "symbol": self.symbol,
                    "asset": self.symbol,
                    "interval": self.interval,
                    "market_type": self.market_type.value,
                    "leverage": self.leverage,
                    "open_time": int(row["open_time"]),
                    "close_time": int(row["close_time"]),
                    "close_price": float(row["close"]),
                    "momentum": decision.momentum,
                    "buy_level": decision.buy_level,
                    "sell_level": decision.sell_level,
                    "signal": decision.signal.value,
                    "position": self.position.to_dict() if self.position else None,
                    "balance_quote": balance,
                }
            )

            return self._tick_result(
                status="processed",
                row=row,
                decision=decision,
                balance=balance,
            )

    def cancel_active_trades(self, reason: str) -> dict[str, Any]:
        self._stop_requested.set()

        with self._lock:
            canceled_order = self._cancel_active_limit_order_locked(reason=reason)

            if self.mode == Mode.LIVE:
                self._prepare_live_reduce_only_exit_locked(reason=reason)

            prior_position = self.position.to_dict() if self.position else None

            if self.position is None:
                result = {
                    "closed_position": False,
                    "cancelled_open_order": canceled_order,
                    "reason": reason,
                    "position": None,
                    "balance_quote": self.session.get_state().get("balance_quote"),
                }
            else:
                close_result = self._close_position_immediately_locked(reason=reason)
                result = {
                    "closed_position": self.position is None,
                    "cancelled_open_order": canceled_order,
                    "reason": reason,
                    "prior_position": prior_position,
                    **close_result,
                }

            if self.mode == Mode.LIVE:
                remaining_orders = self.adapter.get_open_orders(self.symbol)
                if remaining_orders:
                    raise RecoverableExchangeError(
                        f"Cannot complete cancellation: "
                        f"{len(remaining_orders)} open orders remain "
                        f"on {self.symbol}"
                    )

            if self.position is not None:
                raise RecoverableExchangeError(
                    f"Cannot complete cancellation: a position remains on {self.symbol}"
                )

            self.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "session_cancelled",
                    **result,
                }
            )
            return result

    def run_once(self, lookback_bars: int | None = None) -> StrategyDecision | None:
        tick = self.poll_once(lookback_bars=lookback_bars)
        if tick["status"] != "processed":
            return None
        signal = Signal(tick["signal"])
        actions = [
            StrategyAction(
                kind=ActionKind(action["kind"]),
                reason=action["reason"],
                signal=Signal(action["signal"]),
                timestamp=int(action["timestamp"]),
                close_price=float(action["close_price"]),
                momentum=action["momentum"],
                buy_level=action["buy_level"],
                sell_level=action["sell_level"],
            )
            for action in tick["actions"]
        ]
        return StrategyDecision(
            signal=signal,
            actions=actions,
            momentum=tick["momentum"],
            buy_level=tick["buy_level"],
            sell_level=tick["sell_level"],
        )

    def _sync_live_state_from_exchange(
        self,
        *,
        reason: str,
        event_type: str = "live_state_synchronized",
        emit_event: bool = True,
    ) -> None:
        if self.mode != Mode.LIVE:
            return

        balance = self.adapter.get_quote_balance(self.rules.quote_asset)
        live_position = self.adapter.get_position(self.symbol)
        previous_position = self.position.to_dict() if self.position else None

        self.position = live_position
        self.session.update_state(
            balance_quote=balance,
            position=self.position.to_dict() if self.position else None,
        )

        if emit_event:
            self.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": event_type,
                    "symbol": self.symbol,
                    "market_type": self.market_type.value,
                    "reason": reason,
                    "previous_position": previous_position,
                    "exchange_position": self.position.to_dict()
                    if self.position
                    else None,
                    "balance_quote": balance,
                }
            )

    def _tick_result(
        self,
        *,
        status: str,
        row: pd.Series | None,
        decision: StrategyDecision | None,
        balance: float | None,
    ) -> dict[str, Any]:
        candle = None

        if row is not None:
            candle = {
                "open_time": int(row["open_time"]),
                "close_time": int(row["close_time"]),
                "close_price": float(row["close"]),
                "open": float(row["open"]) if "open" in row else None,
                "high": float(row["high"]) if "high" in row else None,
                "low": float(row["low"]) if "low" in row else None,
                "volume": float(row["volume"]) if "volume" in row else None,
            }

        return {
            "observed_at": utc_now_iso(),
            "status": status,
            "mode": self.mode.value,
            "market_type": self.market_type.value,
            "symbol": self.symbol,
            "interval": self.interval,
            "strategy_name": self.strategy.name,
            "leverage": self.leverage,
            "candle": candle,
            "signal": decision.signal.value if decision else None,
            "actions": (
                [action.to_dict() for action in decision.actions] if decision else []
            ),
            "momentum": decision.momentum if decision else None,
            "buy_level": decision.buy_level if decision else None,
            "sell_level": decision.sell_level if decision else None,
            "position": self.position.to_dict() if self.position else None,
            "balance_quote": balance,
        }

    def _current_balance(self, mark_price: float) -> float:
        if self.mode == Mode.MOCK and self.paper:
            return self.paper.equity(mark_price)
        if self.mode == Mode.LIVE:
            return self.adapter.get_quote_balance(self.rules.quote_asset)
        raise RuntimeError("Unsupported mode for balance")

    def _compute_entry_qty(self, price: float) -> float:
        if self.mode == Mode.MOCK and self.paper:
            qty = self.paper.size_qty(
                price, self.sizing, self.rules, leverage=self.leverage
            )
        elif self.mode == Mode.LIVE:
            quote_balance = self.adapter.get_quote_balance(self.rules.quote_asset)
            temp = PaperBroker(self.market_type, quote_balance, self.config.fee_bps)
            qty = temp.size_qty(price, self.sizing, self.rules, leverage=self.leverage)
        else:
            raise RuntimeError("Unsupported mode for sizing")

        notional = qty * price
        if qty <= 0:
            return 0.0
        if self.rules.min_qty and qty < self.rules.min_qty:
            return 0.0
        if self.rules.min_notional and notional < self.rules.min_notional:
            return 0.0
        return qty

    def _execute_action(self, action: StrategyAction, row: pd.Series) -> None:
        price = float(row["close"])
        event_base = {
            "ts": utc_now_iso(),
            "symbol": self.symbol,
            "asset": self.symbol,
            "interval": self.interval,
            "market_type": self.market_type.value,
            "leverage": self.leverage,
            "action": action.kind.value,
            "reason": action.reason,
            "signal": action.signal.value,
            "candle_open_time": int(row["open_time"]),
            "candle_close_time": int(row["close_time"]),
            "price": price,
            "momentum": action.momentum,
            "buy_level": action.buy_level,
            "sell_level": action.sell_level,
        }

        if self._stop_requested.is_set():
            return

        if self.mode == Mode.LIVE and action.kind in {
            ActionKind.ENTER_LONG,
            ActionKind.ENTER_SHORT,
        }:
            self._sync_live_state_from_exchange(
                reason="pre_entry",
                emit_event=False,
            )

            if self.position is not None:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "existing_position_prevents_new_entry",
                        "position": self.position.to_dict(),
                    }
                )
                return

        if action.kind == ActionKind.ENTER_LONG:
            qty = self._compute_entry_qty(price)
            if qty <= 0:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "entry_qty_computed_as_zero",
                    }
                )
                return

            if self.mode == Mode.MOCK and self.paper:
                pos, fee = self.paper.open_position(
                    self.symbol, PositionSide.LONG, qty, price, int(row["close_time"])
                )
                self.position = pos
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": "long",
                        "qty": qty,
                        "entry_price": price,
                        "fee": fee,
                        "execution_policy": "mock_immediate",
                        "position": self.position.to_dict(),
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                execution = self._execute_live_order(
                    side="BUY",
                    quantity=qty,
                    fallback_price=price,
                    reduce_only=False,
                )
                executed_qty = execution["executed_qty"]
                if executed_qty <= _EPSILON:
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "ignored",
                            "message": "entry_not_filled",
                            "execution": execution,
                        }
                    )
                    return

                self._sync_live_state_from_exchange(reason="post_enter_long")
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": "long",
                        "qty": executed_qty,
                        "entry_price": execution["avg_price"] or price,
                        "execution": execution,
                        "position": self.position.to_dict() if self.position else None,
                        "balance_quote": self.session.get_state().get("balance_quote"),
                    }
                )
                return

        if action.kind == ActionKind.ENTER_SHORT:
            if self.market_type == MarketType.SPOT:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "spot_market_cannot_open_short",
                    }
                )
                return

            qty = self._compute_entry_qty(price)
            if qty <= 0:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "entry_qty_computed_as_zero",
                    }
                )
                return

            if self.mode == Mode.MOCK and self.paper:
                pos, fee = self.paper.open_position(
                    self.symbol, PositionSide.SHORT, qty, price, int(row["close_time"])
                )
                self.position = pos
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": "short",
                        "qty": qty,
                        "entry_price": price,
                        "fee": fee,
                        "execution_policy": "mock_immediate",
                        "position": self.position.to_dict(),
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                execution = self._execute_live_order(
                    side="SELL",
                    quantity=qty,
                    fallback_price=price,
                    reduce_only=False,
                )
                executed_qty = execution["executed_qty"]
                if executed_qty <= _EPSILON:
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "ignored",
                            "message": "entry_not_filled",
                            "execution": execution,
                        }
                    )
                    return

                self._sync_live_state_from_exchange(reason="post_enter_short")
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": "short",
                        "qty": executed_qty,
                        "entry_price": execution["avg_price"] or price,
                        "execution": execution,
                        "position": self.position.to_dict() if self.position else None,
                        "balance_quote": self.session.get_state().get("balance_quote"),
                    }
                )
                return

        if action.kind == ActionKind.EXIT_LONG:
            if self.position is None or self.position.side != PositionSide.LONG:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "no_long_position_to_exit",
                    }
                )
                return

            current_position = self.position
            qty = current_position.qty

            if self.mode == Mode.MOCK and self.paper:
                realized_pnl, fee = self.paper.close_position(
                    price, int(row["close_time"])
                )
                self.position = None
                self.session.append_event(
                    {
                        **event_base,
                        "type": "exit",
                        "side": "long",
                        "qty": qty,
                        "exit_price": price,
                        "fee": fee,
                        "realized_pnl": realized_pnl,
                        "execution_policy": "mock_immediate",
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                self._prepare_live_reduce_only_exit_locked(
                    reason=f"{action.reason}_exit_long"
                )

                if self.position is None or self.position.side != PositionSide.LONG:
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "ignored",
                            "message": "no_long_position_to_exit_after_resync",
                        }
                    )
                    return

                current_position = self.position
                qty = current_position.qty

                execution = self._execute_live_order(
                    side="SELL",
                    quantity=qty,
                    fallback_price=price,
                    reduce_only=(self.market_type != MarketType.SPOT),
                )
                executed_qty = execution["executed_qty"]
                if executed_qty <= _EPSILON:
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "ignored",
                            "message": "exit_not_filled",
                            "execution": execution,
                            "position": self.position.to_dict(),
                        }
                    )
                    return

                fill_price = execution["avg_price"] or price
                realized_pnl = (
                    fill_price - current_position.entry_price
                ) * executed_qty

                self._sync_live_state_from_exchange(reason="post_exit_long")

                self.session.append_event(
                    {
                        **event_base,
                        "type": "exit",
                        "side": "long",
                        "qty": executed_qty,
                        "exit_price": fill_price,
                        "realized_pnl": realized_pnl,
                        "execution": execution,
                        "remaining_position": self.position.to_dict()
                        if self.position
                        else None,
                        "balance_quote": self.session.get_state().get("balance_quote"),
                    }
                )
                return

        if action.kind == ActionKind.EXIT_SHORT:
            if self.position is None or self.position.side != PositionSide.SHORT:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "no_short_position_to_exit",
                    }
                )
                return

            current_position = self.position
            qty = current_position.qty

            if self.mode == Mode.MOCK and self.paper:
                realized_pnl, fee = self.paper.close_position(
                    price, int(row["close_time"])
                )
                self.position = None
                self.session.append_event(
                    {
                        **event_base,
                        "type": "exit",
                        "side": "short",
                        "qty": qty,
                        "exit_price": price,
                        "fee": fee,
                        "realized_pnl": realized_pnl,
                        "execution_policy": "mock_immediate",
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                self._prepare_live_reduce_only_exit_locked(
                    reason=f"{action.reason}_exit_short"
                )

                if self.position is None or self.position.side != PositionSide.SHORT:
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "ignored",
                            "message": "no_short_position_to_exit_after_resync",
                        }
                    )
                    return

                current_position = self.position
                qty = current_position.qty

                execution = self._execute_live_order(
                    side="BUY",
                    quantity=qty,
                    fallback_price=price,
                    reduce_only=True,
                )
                executed_qty = execution["executed_qty"]
                if executed_qty <= _EPSILON:
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "ignored",
                            "message": "exit_not_filled",
                            "execution": execution,
                            "position": self.position.to_dict(),
                        }
                    )
                    return

                fill_price = execution["avg_price"] or price
                realized_pnl = (
                    current_position.entry_price - fill_price
                ) * executed_qty

                self._sync_live_state_from_exchange(reason="post_exit_short")

                self.session.append_event(
                    {
                        **event_base,
                        "type": "exit",
                        "side": "short",
                        "qty": executed_qty,
                        "exit_price": fill_price,
                        "realized_pnl": realized_pnl,
                        "execution": execution,
                        "remaining_position": self.position.to_dict()
                        if self.position
                        else None,
                        "balance_quote": self.session.get_state().get("balance_quote"),
                    }
                )
                return

    def _execute_live_order(
        self,
        *,
        side: str,
        quantity: float,
        fallback_price: float,
        reduce_only: bool,
    ) -> dict[str, Any]:
        requested_qty = float(quantity)

        if requested_qty <= _EPSILON:
            return {
                "policy": "noop",
                "requested_qty": requested_qty,
                "executed_qty": 0.0,
                "avg_price": None,
                "status": "ZERO_QTY",
                "exchange_response": None,
            }

        if not self.config.live_prefer_limit_orders:
            market_resp = self.adapter.place_market_order(
                self.symbol,
                side,
                requested_qty,
                reduce_only=reduce_only,
            )
            return self._single_order_execution(
                policy="market",
                requested_qty=requested_qty,
                response=market_resp,
                fallback_price=fallback_price,
            )

        deadline = time.monotonic() + self.config.live_limit_order_timeout_seconds
        last_reject: Exception | None = None

        while time.monotonic() < deadline:
            if self._stop_requested.is_set():
                return {
                    "policy": "post_only_limit_aborted",
                    "requested_qty": requested_qty,
                    "executed_qty": 0.0,
                    "avg_price": None,
                    "status": "ABORTED",
                    "exchange_response": None,
                }

            book = self.adapter.get_book_ticker(self.symbol)
            limit_price = self._post_only_limit_price(side=side, book=book)

            try:
                limit_resp = self.adapter.place_limit_order(
                    self.symbol,
                    side,
                    requested_qty,
                    limit_price,
                    reduce_only=reduce_only,
                    post_only=True,
                )
            except Exception as exc:
                if hasattr(
                    self.adapter, "is_post_only_reject"
                ) and self.adapter.is_post_only_reject(exc):
                    last_reject = exc
                    time.sleep(self.config.live_order_status_poll_seconds)
                    continue
                raise

            order_id = int(limit_resp["orderId"])
            self._active_limit_order = {
                "order_id": order_id,
                "side": side,
                "quantity": requested_qty,
                "reduce_only": reduce_only,
                "price": limit_price,
            }

            final_limit_state = limit_resp

            try:
                while time.monotonic() < deadline:
                    if self._stop_requested.is_set():
                        break

                    time.sleep(self.config.live_order_status_poll_seconds)
                    final_limit_state = self.adapter.get_order(self.symbol, order_id)
                    status = str(final_limit_state.get("status", "")).upper()

                    if status == "FILLED":
                        return self._single_order_execution(
                            policy="post_only_limit",
                            requested_qty=requested_qty,
                            response=final_limit_state,
                            fallback_price=limit_price,
                        )

                    if status in {"CANCELED", "EXPIRED", "REJECTED"}:
                        break

                cancel_resp = self.adapter.cancel_order(self.symbol, order_id)
                final_limit_state = self.adapter.get_order(self.symbol, order_id)
                limit_execution = self._single_order_execution(
                    policy="post_only_limit_cancelled",
                    requested_qty=requested_qty,
                    response=final_limit_state,
                    fallback_price=limit_price,
                    exchange_response={
                        "placement": limit_resp,
                        "cancel": cancel_resp,
                        "final": final_limit_state,
                    },
                )

                if self._stop_requested.is_set():
                    return limit_execution

                remaining_qty = max(
                    requested_qty - limit_execution["executed_qty"],
                    0.0,
                )
                remaining_qty = floor_to_step(remaining_qty, self.rules.step_size)

                if remaining_qty <= _EPSILON:
                    return limit_execution

                market_resp = self.adapter.place_market_order(
                    self.symbol,
                    side,
                    remaining_qty,
                    reduce_only=reduce_only,
                )
                market_execution = self._single_order_execution(
                    policy="market_remainder",
                    requested_qty=remaining_qty,
                    response=market_resp,
                    fallback_price=fallback_price,
                )

                total_executed = (
                    limit_execution["executed_qty"] + market_execution["executed_qty"]
                )
                avg_price = self._weighted_avg_price(
                    qty_a=limit_execution["executed_qty"],
                    price_a=limit_execution["avg_price"],
                    qty_b=market_execution["executed_qty"],
                    price_b=market_execution["avg_price"],
                )

                return {
                    "policy": "post_only_limit_then_market",
                    "requested_qty": requested_qty,
                    "executed_qty": total_executed,
                    "avg_price": avg_price,
                    "status": "FILLED"
                    if total_executed + _EPSILON >= requested_qty
                    else "PARTIALLY_FILLED",
                    "exchange_response": {
                        "limit": limit_execution["exchange_response"],
                        "market_remainder": market_execution["exchange_response"],
                    },
                }
            finally:
                status = str(final_limit_state.get("status", "")).upper()

                if status in {
                    "FILLED",
                    "CANCELED",
                    "EXPIRED",
                    "EXPIRED_IN_MATCH",
                    "REJECTED",
                }:
                    self._active_limit_order = None

        market_resp = self.adapter.place_market_order(
            self.symbol,
            side,
            requested_qty,
            reduce_only=reduce_only,
        )
        market_execution = self._single_order_execution(
            policy="market_after_post_only_timeout",
            requested_qty=requested_qty,
            response=market_resp,
            fallback_price=fallback_price,
        )
        if last_reject is not None:
            market_execution["post_only_reject"] = str(last_reject)
        return market_execution

    def _single_order_execution(
        self,
        *,
        policy: str,
        requested_qty: float,
        response: dict[str, Any],
        fallback_price: float,
        exchange_response: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        executed_qty = float(response.get("executedQty", 0.0) or 0.0)
        avg_price = (
            self.adapter.parse_fill_price(response, fallback_price)
            if executed_qty > _EPSILON
            else None
        )
        return {
            "policy": policy,
            "requested_qty": requested_qty,
            "executed_qty": executed_qty,
            "avg_price": avg_price,
            "status": str(response.get("status", "UNKNOWN")).upper(),
            "exchange_response": exchange_response if exchange_response else response,
        }

    @staticmethod
    def _weighted_avg_price(
        *,
        qty_a: float,
        price_a: float | None,
        qty_b: float,
        price_b: float | None,
    ) -> float | None:
        total_qty = qty_a + qty_b
        if total_qty <= _EPSILON:
            return None
        total_value = 0.0
        if qty_a > _EPSILON and price_a is not None:
            total_value += qty_a * price_a
        if qty_b > _EPSILON and price_b is not None:
            total_value += qty_b * price_b
        return total_value / total_qty if total_value > 0 else None

    def _post_only_limit_price(self, *, side: str, book: dict[str, float]) -> float:
        side_upper = side.upper()
        if side_upper == "BUY":
            return float(book["bid_price"])
        if side_upper == "SELL":
            return float(book["ask_price"])
        raise ValueError(f"Unsupported side: {side}")

    def _cancel_active_limit_order_locked(
        self,
        reason: str,
    ) -> dict[str, Any] | None:
        if self.mode != Mode.LIVE or self._active_limit_order is None:
            return None

        order = dict(self._active_limit_order)
        order_id = int(order["order_id"])

        terminal_statuses = {
            "FILLED",
            "CANCELED",
            "EXPIRED",
            "EXPIRED_IN_MATCH",
            "REJECTED",
        }

        final_state = self.adapter.get_order(self.symbol, order_id)
        status = str(final_state.get("status", "")).upper()
        cancel_response = None

        if status not in terminal_statuses:
            try:
                cancel_response = self.adapter.cancel_order(
                    self.symbol,
                    order_id,
                )
            except BinanceAPIError as exc:
                # The order may have filled between the query and cancellation.
                # Confirm its state instead of assuming cancellation succeeded.
                if exc.code != -2011:
                    raise

            final_state = self.adapter.get_order(self.symbol, order_id)
            status = str(final_state.get("status", "")).upper()

        if status not in terminal_statuses:
            raise RecoverableExchangeError(
                f"Order {order_id} on {self.symbol} remains active "
                f"after cancellation; status={status}"
            )

        self._active_limit_order = None

        self._sync_live_state_from_exchange(reason=f"{reason}_position_sync")

        event = {
            "ts": utc_now_iso(),
            "type": "pending_limit_order_reconciled",
            "reason": reason,
            "symbol": self.symbol,
            "order_id": order_id,
            "side": order["side"],
            "requested_qty": order["quantity"],
            "reduce_only": order["reduce_only"],
            "price": order["price"],
            "cancel_response": cancel_response,
            "final_state": final_state,
        }
        self.session.append_event(event)
        return event

    def _close_position_immediately_locked(self, reason: str) -> dict[str, Any]:
        exit_price = self.adapter.get_last_price(self.symbol)
        balance_before = self.session.get_state().get("balance_quote")

        if self.mode == Mode.MOCK and self.paper:
            if self.position is None:
                return {
                    "exit_price": exit_price,
                    "balance_quote": balance_before,
                    "execution": None,
                }

            realized_pnl, fee = self.paper.close_position(exit_price, now_ms())
            self.position = None
            balance = self.paper.equity(exit_price)
            self.session.update_state(balance_quote=balance, position=None)
            return {
                "exit_price": exit_price,
                "balance_quote": balance,
                "realized_pnl": realized_pnl,
                "fee": fee,
                "execution": {
                    "policy": "cancel_market_close_mock",
                    "requested_qty": None,
                    "executed_qty": None,
                    "avg_price": exit_price,
                    "status": "FILLED",
                },
            }

        if self.mode == Mode.LIVE:
            self._prepare_live_reduce_only_exit_locked(reason=reason)

            if self.position is None:
                balance = self.adapter.get_quote_balance(self.rules.quote_asset)
                self.session.update_state(balance_quote=balance, position=None)
                return {
                    "exit_price": exit_price,
                    "balance_quote": balance,
                    "execution": None,
                }

            position = self.position
            side = "SELL" if position.side == PositionSide.LONG else "BUY"
            resp = self.adapter.place_market_order(
                self.symbol,
                side,
                position.qty,
                reduce_only=(self.market_type != MarketType.SPOT),
            )
            execution = self._single_order_execution(
                policy="cancel_market_close",
                requested_qty=position.qty,
                response=resp,
                fallback_price=exit_price,
            )
            executed_qty = execution["executed_qty"]
            fill_price = execution["avg_price"] or exit_price

            if position.side == PositionSide.LONG:
                realized_pnl = (fill_price - position.entry_price) * executed_qty
            else:
                realized_pnl = (position.entry_price - fill_price) * executed_qty

            self._sync_live_state_from_exchange(reason="post_immediate_close")

            return {
                "exit_price": fill_price,
                "balance_quote": self.session.get_state().get("balance_quote"),
                "realized_pnl": realized_pnl,
                "execution": execution,
                "remaining_position": self.position.to_dict()
                if self.position
                else None,
            }

        raise RuntimeError("Unsupported mode for immediate close")
