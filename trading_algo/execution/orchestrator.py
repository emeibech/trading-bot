from __future__ import annotations

import math
import threading
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any

import pandas as pd

from ..config import AppConfig
from ..exchange.base import ExchangeAdapter
from ..exchange.errors import (
    BinanceAPIError,
    OrderSubmissionUncertain,
    RecoverableExchangeError,
)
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
from ..storage.candle_cache import CandleHistoryUnavailable, ClosedCandleCache
from ..storage.session_store import SessionStore
from ..strategies.base import Strategy
from ..utils import interval_to_ms, normalize_interval, now_ms, utc_now_iso
from .paper_broker import PaperBroker

_EPSILON = 1e-12


class TradeOrchestrator:
    _TERMINAL_ORDER_STATUSES = frozenset(
        {
            "FILLED",
            "CANCELED",
            "EXPIRED",
            "EXPIRED_IN_MATCH",
            "REJECTED",
        }
    )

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

        self._trading_suspended = self.mode == Mode.LIVE and bool(
            state.get("trading_suspended", False)
        )

        if self.mode == Mode.LIVE:
            self._active_limit_order = state.get("active_limit_order")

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
                leverage_response = self.adapter.set_leverage(
                    self.symbol,
                    self.leverage,
                )
                self.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "leverage_configured",
                        "symbol": self.symbol,
                        "market_type": self.market_type.value,
                        "requested_leverage": self.leverage,
                        "exchange_response": leverage_response,
                    }
                )

            self._sync_live_state_from_exchange(reason="session_start")

    def _set_active_limit_order(
        self,
        order: dict[str, Any] | None,
    ) -> None:
        """
        Keep acknowledged pending-order identity outside the event history.

        Assign memory first: a persistence failure must not make the current
        process forget an order that may already be live.
        """
        self._active_limit_order = order
        self.session.update_state(active_limit_order=order)

    def suspend_trading(
        self,
        reason: str,
        *,
        order_id: int | None = None,
    ) -> None:
        """
        Block strategy submissions without canceling orders or closing positions.

        Suspension is intentionally sticky. Observing a flat position does not
        prove that an unresolved order can no longer execute.
        """
        with self._lock:
            self._trading_suspended = True

            if order_id is None and self._active_limit_order is not None:
                order_id = self._active_limit_order.get("order_id")

            self.session.update_state(
                trading_suspended=True,
                suspension_reason=reason,
                active_limit_order=self._active_limit_order,
                unresolved_order={
                    "symbol": self.symbol,
                    "order_id": order_id,
                    "active_limit_order": self._active_limit_order,
                    "reason": reason,
                    "observed_at": utc_now_iso(),
                },
            )

    def observe_only(self) -> dict[str, Any]:
        """Refresh live position/balance without evaluating or executing a strategy."""
        with self._lock:
            if self._stop_requested.is_set():
                return self._tick_result(
                    status="stopping",
                    row=None,
                    decision=None,
                    balance=None,
                )

            if self.mode == Mode.LIVE:
                self._sync_live_state_from_exchange(
                    reason="suspended_observation",
                    emit_event=False,
                )

            return self._tick_result(
                status="paused" if self._trading_suspended else "observing",
                row=None,
                decision=None,
                balance=self.session.get_state().get("balance_quote"),
            )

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

    def poll_once(
        self,
        lookback_bars: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._stop_requested.is_set():
                return self._tick_result(
                    status="stopping",
                    row=None,
                    decision=None,
                    balance=None,
                )

            if self._trading_suspended:
                return self.observe_only()

            if self.mode == Mode.LIVE and self._active_limit_order is not None:
                self._cancel_active_limit_order_locked(reason="reconcile_previous_tick")

            required_lookback = self.strategy.lookback_bars(self.interval)
            lookback = required_lookback if lookback_bars is None else lookback_bars

            if (
                isinstance(lookback, bool)
                or not isinstance(lookback, int)
                or lookback < required_lookback
            ):
                raise ValueError(
                    f"lookback_bars must be an integer >= {required_lookback} "
                    f"for strategy {self.strategy.name}"
                )

            history = getattr(self, "_closed_candle_cache", None)
            if history is None:
                history = ClosedCandleCache(
                    self.session.session_file().with_suffix(".candles.sqlite3"),
                    symbol=self.symbol,
                    interval=self.interval,
                    market_type=self.market_type.value,
                    exchange_url=self.adapter.base_url,
                )
                self._closed_candle_cache = history

            try:
                candles = history.recent_closed(
                    self.adapter,
                    lookback=lookback,
                )
            except CandleHistoryUnavailable as exc:
                error = str(exc)

                # Avoid appending the same waiting event on every duplicate poll.
                if getattr(self, "_last_history_error", None) != error:
                    self.session.append_event(
                        {
                            "ts": utc_now_iso(),
                            "type": "candle_history_unavailable",
                            "symbol": self.symbol,
                            "interval": self.interval,
                            "error": error,
                        }
                    )
                    self._last_history_error = error

                state = self.session.get_state()
                result = self._tick_result(
                    status="waiting_for_history",
                    row=None,
                    decision=None,
                    balance=state.get("balance_quote"),
                )
                result["error"] = error
                return result

            self._last_history_error = None

            if candles.empty:
                return self._tick_result(
                    status="no_candles",
                    row=None,
                    decision=None,
                    balance=None,
                )

            # Strategy configuration is fixed for this orchestrator's lifetime.
            # Reuse preparation on duplicate polls of the same closed window.
            prepared_key = (
                id(self.strategy),
                int(candles.iloc[0]["open_time"]),
                int(candles.iloc[-1]["open_time"]),
                len(candles),
            )
            if getattr(self, "_prepared_history_key", None) != prepared_key:
                self._prepared_history = self.strategy.prepare(candles)
                self._prepared_history_key = prepared_key

            prepared = self._prepared_history
            idx = len(prepared) - 1
            row = prepared.iloc[idx]

            if self.mode == Mode.LIVE:
                self._sync_live_state_from_exchange(
                    reason="pre_decision",
                    emit_event=False,
                )

            decision = self.strategy.decide(
                prepared,
                idx,
                self.position,
            )

            last_open_time = int(row["open_time"])
            state = self.session.get_state()
            last_processed = state.get("last_processed_open_time")

            if last_processed is not None and int(last_processed) >= last_open_time:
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
                candle_history={
                    "file": str(history.path),
                    "last_ingested_open_time": int(candles.iloc[-1]["open_time"]),
                    "retained_bars": len(candles),
                    "requested_bars": lookback,
                },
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
                        "Cannot complete cancellation: "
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

    def run_once(
        self,
        lookback_bars: int | None = None,
    ) -> StrategyDecision | None:
        tick = self.poll_once(lookback_bars=lookback_bars)

        if tick["status"] != "processed":
            return None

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
            signal=Signal(tick["signal"]),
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
                    "exchange_position": (
                        self.position.to_dict() if self.position else None
                    ),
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
        diagnostics: dict[str, Any] = {}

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
            diagnostics = self.strategy.diagnostics(row)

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
            "diagnostics": diagnostics,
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
                price,
                self.sizing,
                self.rules,
                leverage=self.leverage,
            )
        elif self.mode == Mode.LIVE:
            quote_balance = self.adapter.get_quote_balance(self.rules.quote_asset)
            sizing_broker = PaperBroker(
                self.market_type,
                quote_balance,
                self.config.fee_bps,
            )
            qty = sizing_broker.size_qty(
                price,
                self.sizing,
                self.rules,
                leverage=self.leverage,
            )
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

    def _execute_action(
        self,
        action: StrategyAction,
        row: pd.Series,
    ) -> None:
        price = float(row["close"])

        expires_at_ms = int(row["close_time"]) + 1 + interval_to_ms(self.interval)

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
                position, fee = self.paper.open_position(
                    self.symbol,
                    PositionSide.LONG,
                    qty,
                    price,
                    int(row["close_time"]),
                )
                self.position = position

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
                    expires_at_ms=expires_at_ms,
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
                        "position": (
                            self.position.to_dict() if self.position else None
                        ),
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
                position, fee = self.paper.open_position(
                    self.symbol,
                    PositionSide.SHORT,
                    qty,
                    price,
                    int(row["close_time"]),
                )
                self.position = position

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
                    expires_at_ms=expires_at_ms,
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
                        "position": (
                            self.position.to_dict() if self.position else None
                        ),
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
                    price,
                    int(row["close_time"]),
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
                    reduce_only=self.market_type != MarketType.SPOT,
                    expires_at_ms=expires_at_ms,
                    force_market=action.reason == "stop_loss",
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
                        "remaining_position": (
                            self.position.to_dict() if self.position else None
                        ),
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
                    price,
                    int(row["close_time"]),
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
                    expires_at_ms=expires_at_ms,
                    force_market=action.reason == "stop_loss",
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
                        "remaining_position": (
                            self.position.to_dict() if self.position else None
                        ),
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
        expires_at_ms: int,
        force_market: bool = False,
    ) -> dict[str, Any]:
        """
        Regular executions remain post-only inside a fixed ±2 bps price band.

        Stop-loss execution bypasses the maker policy. Explicit session
        cancellation continues to use _close_position_immediately_locked().

        Expiry initiates cancellation; exchange latency can delay settlement.
        """
        side = side.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError(f"Unsupported side: {side}")

        requested_qty = float(quantity)
        if not math.isfinite(requested_qty) or requested_qty < 0:
            raise ValueError("order quantity must be finite and non-negative")
        if not math.isfinite(fallback_price) or fallback_price <= 0:
            raise ValueError("reference price must be positive and finite")

        empty_execution = {
            "requested_qty": requested_qty,
            "executed_qty": 0.0,
            "avg_price": None,
            "exchange_response": None,
        }

        if requested_qty <= _EPSILON:
            return {
                **empty_execution,
                "policy": "noop",
                "status": "ZERO_QTY",
            }

        if self._stop_requested.is_set():
            return {
                **empty_execution,
                "policy": "order_aborted",
                "status": "ABORTED",
            }

        if self._active_limit_order is not None:
            raise RecoverableExchangeError(
                "Cannot submit while a previous limit order remains unresolved"
            )

        if force_market:
            response = self.adapter.place_market_order(
                self.symbol,
                side,
                requested_qty,
                reduce_only=reduce_only,
            )
            return self._single_order_execution(
                policy="stop_loss_market",
                requested_qty=requested_qty,
                response=response,
                fallback_price=fallback_price,
            )

        # These defaults define the agreed execution policy rather than exposing
        # a collection of independent tuning parameters.
        poll_seconds = 5.0
        minimum_rest_seconds = 30.0
        tolerance = Decimal("0.0002")  # 0.02% = 2 bps

        reference = Decimal(str(fallback_price))
        tick = Decimal(str(self.rules.tick_size))
        step = Decimal(str(self.rules.step_size))
        epsilon = Decimal(str(_EPSILON))
        requested = Decimal(str(requested_qty))
        executed = Decimal(0)

        if not tick.is_finite() or tick <= 0:
            raise ValueError("maker execution requires a positive symbol tick_size")
        if not step.is_finite() or step <= 0:
            raise ValueError("maker execution requires a positive symbol step_size")

        def round_price(price: Decimal, rounding: str) -> Decimal:
            return (price / tick).to_integral_value(rounding=rounding) * tick

        lower = round_price(
            reference * (1 - tolerance),
            ROUND_CEILING,
        )
        upper = round_price(
            reference * (1 + tolerance),
            ROUND_FLOOR,
        )
        reprice_threshold = 2 * tick

        # All actions for the candle receive the same absolute expiry.
        deadline = time.monotonic() + max(
            (expires_at_ms - now_ms()) / 1000.0,
            0.0,
        )

        active: dict[str, Any] | None = None
        avg_price: float | None = None
        responses: list[dict[str, Any]] = []
        last_reject: str | None = None
        end_reason = "expired"

        def remaining_quantity() -> Decimal:
            remaining = requested - executed
            if remaining < -epsilon:
                raise OrderSubmissionUncertain(
                    "Orders report more execution than requested"
                )
            return (max(remaining, Decimal(0)) // step) * step

        def finish_active(reason: str) -> None:
            nonlocal active, executed, avg_price

            if active is None:
                return

            # A fresh query resolves fills that occurred since the last poll,
            # including fills racing with cancellation.
            final_state, cancel_response = self._settle_limit_order_locked(
                active["order_id"],
            )
            execution = self._single_order_execution(
                policy="post_only_limit",
                requested_qty=float(active["quantity"]),
                response=final_state,
                fallback_price=float(active["price"]),
                exchange_response={
                    "placement": active["placement"],
                    "cancel": cancel_response,
                    "final": final_state,
                    "settlement_reason": reason,
                },
            )
            filled = Decimal(str(execution["executed_qty"]))
            if executed + filled > requested + epsilon:
                raise OrderSubmissionUncertain(
                    "Orders report more execution than requested"
                )

            avg_price = self._weighted_avg_price(
                qty_a=float(executed),
                price_a=avg_price,
                qty_b=float(filled),
                price_b=execution["avg_price"],
            )
            executed += filled
            responses.append(execution["exchange_response"])

            # Account each order exactly once, after its execution is final.
            self._set_active_limit_order(None)
            active = None

        def wait_for_next_poll() -> None:
            self._stop_requested.wait(
                timeout=min(
                    poll_seconds,
                    max(deadline - time.monotonic(), 0.0),
                )
            )

        if lower > upper:
            end_reason = "empty_price_band"
        else:
            while not self._stop_requested.is_set() and time.monotonic() < deadline:
                if active is not None:
                    state = self.adapter.get_order(
                        self.symbol,
                        active["order_id"],
                    )
                    if (
                        str(state.get("status", "")).upper()
                        in self._TERMINAL_ORDER_STATUSES
                    ):
                        finish_active("terminal")

                remaining = remaining_quantity()
                if remaining <= epsilon:
                    end_reason = "quantity_complete"
                    break

                book = self.adapter.get_book_ticker(self.symbol)
                bid = Decimal(str(book["bid_price"]))
                ask = Decimal(str(book["ask_price"]))

                if not bid.is_finite() or not ask.is_finite() or bid <= 0 or ask <= bid:
                    wait_for_next_poll()
                    continue

                if side == "BUY":
                    candidate = round_price(min(bid, upper), ROUND_FLOOR)
                    valid = lower <= candidate <= upper and candidate < ask
                else:
                    candidate = round_price(max(ask, lower), ROUND_CEILING)
                    valid = lower <= candidate <= upper and candidate > bid

                if self._stop_requested.is_set() or time.monotonic() >= deadline:
                    break

                if active is not None:
                    rested = time.monotonic() - active["submitted_at"]
                    improvement = (
                        candidate - active["price"]
                        if side == "BUY"
                        else active["price"] - candidate
                    )

                    if (
                        valid
                        and rested >= minimum_rest_seconds
                        and improvement >= reprice_threshold
                    ):
                        finish_active("reprice")
                        # Refresh quotes and remaining quantity before replacement.
                        continue

                    wait_for_next_poll()
                    continue

                if not valid:
                    wait_for_next_poll()
                    continue

                if remaining < Decimal(
                    str(self.rules.min_qty)
                ) or remaining * candidate < Decimal(str(self.rules.min_notional)):
                    end_reason = "untradable_remainder"
                    break

                try:
                    placement = self.adapter.place_limit_order(
                        self.symbol,
                        side,
                        float(remaining),
                        float(candidate),
                        reduce_only=reduce_only,
                        post_only=True,
                    )
                except BinanceAPIError as exc:
                    spot_reject = (
                        self.market_type == MarketType.SPOT
                        and exc.code == -2010
                        and "order would immediately match and take" in str(exc).lower()
                    )
                    if exc.code != -5022 and not spot_reject:
                        raise
                    last_reject = str(exc)
                    wait_for_next_poll()
                    continue

                if placement.get("orderId") is None:
                    raise OrderSubmissionUncertain(
                        "Limit placement has no order ID; reconcile before resuming"
                    )

                active = {
                    "order_id": int(placement["orderId"]),
                    "quantity": remaining,
                    "price": candidate,
                    "placement": placement,
                    "submitted_at": time.monotonic(),
                }
                self._set_active_limit_order(
                    {
                        "order_id": active["order_id"],
                        "side": side,
                        "quantity": float(remaining),
                        "reduce_only": reduce_only,
                        "price": float(candidate),
                        "placement": placement,
                    }
                )
                self.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "limit_order_submitted",
                        "symbol": self.symbol,
                        "order_id": active["order_id"],
                        "side": side,
                        "quantity": float(remaining),
                        "reduce_only": reduce_only,
                        "price": float(candidate),
                        "reference_price": fallback_price,
                        "lower_bound": float(lower),
                        "upper_bound": float(upper),
                        "expires_at_ms": expires_at_ms,
                        "placement": placement,
                    }
                )
                wait_for_next_poll()

        stopped = self._stop_requested.is_set()
        finish_active("stopped" if stopped else end_reason)

        if executed + epsilon >= requested:
            status = "FILLED"
        elif stopped:
            status = "STOPPED" if executed > epsilon else "ABORTED"
        elif executed > epsilon:
            status = "PARTIALLY_FILLED"
        else:
            status = "NOT_FILLED"

        return {
            "policy": "bounded_post_only",
            "requested_qty": requested_qty,
            "executed_qty": float(executed),
            "unfilled_qty": float(max(requested - executed, Decimal(0))),
            "avg_price": avg_price,
            "status": status,
            "end_reason": "stopped" if stopped else end_reason,
            "reference_price": fallback_price,
            "price_tolerance_bps": 2.0,
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "expires_at_ms": expires_at_ms,
            "exchange_response": {
                "limits": responses,
                "market_remainder": None,
            },
            "post_only_reject": last_reject,
        }

    def _settle_limit_order_locked(
        self,
        order_id: int,
        *,
        known_state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """
        Ensures a limit order cannot receive additional fills.

        Returns its terminal state and any cancellation response.
        A failed cancellation is not evidence of zero execution.
        """
        state = (
            known_state
            if known_state is not None
            else self.adapter.get_order(self.symbol, order_id)
        )
        status = str(state.get("status", "")).upper()
        cancel_response = None

        if status not in self._TERMINAL_ORDER_STATUSES:
            # Refresh before cancelling; the polling snapshot may be old.
            state = self.adapter.get_order(
                self.symbol,
                order_id,
            )
            status = str(state.get("status", "")).upper()

        if status not in self._TERMINAL_ORDER_STATUSES:
            try:
                cancel_response = self.adapter.cancel_order(
                    self.symbol,
                    order_id,
                )
            except BinanceAPIError as exc:
                if exc.code != -2011:
                    raise

                # It may have filled, expired, or been cancelled between
                # the query and cancellation. Only a query resolves that.
                state = self.adapter.get_order(
                    self.symbol,
                    order_id,
                )
            else:
                cancel_status = str(cancel_response.get("status", "")).upper()

                if cancel_status in self._TERMINAL_ORDER_STATUSES:
                    state = cancel_response
                else:
                    state = self.adapter.get_order(
                        self.symbol,
                        order_id,
                    )

        status = str(state.get("status", "")).upper()

        if status not in self._TERMINAL_ORDER_STATUSES:
            raise RecoverableExchangeError(
                f"Cannot confirm terminal state for order {order_id} "
                f"on {self.symbol}; status={status or 'UNKNOWN'}. "
                "No market fallback was submitted."
            )

        return state, cancel_response

    def _single_order_execution(
        self,
        *,
        policy: str,
        requested_qty: float,
        response: dict[str, Any],
        fallback_price: float,
        exchange_response: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        original_response = response
        status = str(response.get("status", "")).upper()

        if status not in self._TERMINAL_ORDER_STATUSES:
            order_id = response.get("orderId")

            if order_id is None:
                raise OrderSubmissionUncertain(
                    "Order response has no terminal status or order ID; "
                    "execution cannot be confirmed safely"
                )

            try:
                response = self.adapter.get_order(
                    self.symbol,
                    int(order_id),
                )
            except (
                RecoverableExchangeError,
                BinanceAPIError,
            ) as exc:
                # Do not replay a successful submission whose execution
                # could not be confirmed.
                raise OrderSubmissionUncertain(
                    f"Cannot confirm execution of order {order_id} "
                    f"on {self.symbol}; verify Binance state before resuming"
                ) from exc

            status = str(response.get("status", "")).upper()

            if status not in self._TERMINAL_ORDER_STATUSES:
                raise OrderSubmissionUncertain(
                    f"Order {order_id} on {self.symbol} remains "
                    f"{status or 'UNKNOWN'}; execution is not final"
                )

        try:
            executed_qty = float(response["executedQty"])
        except (KeyError, TypeError, ValueError) as exc:
            raise OrderSubmissionUncertain(
                "Final order response has no valid executed quantity"
            ) from exc

        if not math.isfinite(executed_qty) or executed_qty < 0:
            raise OrderSubmissionUncertain(
                "Final order response contains an invalid executed quantity"
            )

        avg_price = (
            self.adapter.parse_fill_price(
                response,
                fallback_price,
            )
            if executed_qty > _EPSILON
            else None
        )

        if exchange_response is not None:
            response_details = exchange_response
        elif response is original_response:
            response_details = response
        else:
            response_details = {
                "placement": original_response,
                "final": response,
            }

        return {
            "policy": policy,
            "requested_qty": requested_qty,
            "executed_qty": executed_qty,
            "avg_price": avg_price,
            "status": status,
            "exchange_response": response_details,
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

    def _post_only_limit_price(
        self,
        *,
        side: str,
        book: dict[str, float],
    ) -> float:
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

        final_state, cancel_response = self._settle_limit_order_locked(
            order_id,
            known_state=order.get("placement"),
        )

        execution = self._single_order_execution(
            policy="pending_limit_order_reconciled",
            requested_qty=float(order["quantity"]),
            response=final_state,
            fallback_price=float(order["price"]),
        )

        self._sync_live_state_from_exchange(reason=f"{reason}_position_sync")

        event = {
            "ts": utc_now_iso(),
            "type": "pending_limit_order_reconciled",
            "reason": reason,
            "symbol": self.symbol,
            "order_id": order_id,
            "side": order["side"],
            "requested_qty": order["quantity"],
            "executed_qty": execution["executed_qty"],
            "reduce_only": order["reduce_only"],
            "price": order["price"],
            "cancel_response": cancel_response,
            "final_state": final_state,
        }

        self.session.append_event(event)
        self._set_active_limit_order(None)

        return event

    def _close_position_immediately_locked(
        self,
        reason: str,
    ) -> dict[str, Any]:
        exit_price = self.adapter.get_last_price(self.symbol)
        balance_before = self.session.get_state().get("balance_quote")

        if self.mode == Mode.MOCK and self.paper:
            if self.position is None:
                return {
                    "exit_price": exit_price,
                    "balance_quote": balance_before,
                    "execution": None,
                }

            realized_pnl, fee = self.paper.close_position(
                exit_price,
                now_ms(),
            )
            self.position = None
            balance = self.paper.equity(exit_price)

            self.session.update_state(
                balance_quote=balance,
                position=None,
            )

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
                self.session.update_state(
                    balance_quote=balance,
                    position=None,
                )

                return {
                    "exit_price": exit_price,
                    "balance_quote": balance,
                    "execution": None,
                }

            position = self.position
            side = "SELL" if position.side == PositionSide.LONG else "BUY"

            response = self.adapter.place_market_order(
                self.symbol,
                side,
                position.qty,
                reduce_only=self.market_type != MarketType.SPOT,
            )
            execution = self._single_order_execution(
                policy="cancel_market_close",
                requested_qty=position.qty,
                response=response,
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
                "remaining_position": (
                    self.position.to_dict() if self.position else None
                ),
            }

        raise RuntimeError("Unsupported mode for immediate close")
