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
from .entry_policy import EntryPolicy
from .paper_broker import PaperBroker
from .position_risk import PositionRiskManager, TrailingStopLoss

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
        entry_offset: float = 0.0,
        trailing_stop_loss: TrailingStopLoss | None = None,
    ) -> None:
        self.entry_policy = EntryPolicy(entry_offset)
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
        self.risk = PositionRiskManager(trailing_stop_loss, strategy)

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
        self.risk.restore(state.get("position_risk"))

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
                balance_quote=state.get(
                    "paper_cash_balance",
                    state.get("balance_quote"),
                ),
                fee_bps=config.fee_bps,
                position_dict=state.get("position"),
                default_initial_balance=config.mock_initial_balance,
                pending_entry=state.get("pending_entry"),
            )
            self.position = self.paper.position

            if state.get("balance_quote") is None:
                self.session.update_state(
                    balance_quote=self.paper.cash_balance,
                    paper_cash_balance=self.paper.cash_balance,
                )

        self.session.update_state(entry_offset=self.entry_policy.offset)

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

        self.risk.sync_position(self.position)
        self.session.update_state(position_risk=self.risk.to_dict())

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

        # Stop any unfilled entry remainder before closing the filled position.
        self._cancel_active_limit_order_locked(reason=reason)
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
                "entry_offset": self.entry_policy.offset,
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
                if self._active_limit_order.get("policy") == "offset_entry":
                    self._reconcile_offset_entry_locked(
                        reason="scheduled_observation",
                    )
                else:
                    self._cancel_active_limit_order_locked(
                        reason="reconcile_previous_tick",
                    )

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

                result = self._tick_result(
                    status="waiting_for_history",
                    row=None,
                    decision=None,
                    balance=self.session.get_state().get("balance_quote"),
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

            if self.mode == Mode.MOCK and self.paper:
                self._process_paper_pending_entry_locked(candles)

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

            self.risk.sync_position(self.position)

            last_open_time = int(row["open_time"])
            state = self.session.get_state()
            last_processed = state.get("last_processed_open_time")
            duplicate = (
                last_processed is not None and int(last_processed) >= last_open_time
            )

            if duplicate and not self.risk.exit_pending:
                self.session.update_state(position_risk=self.risk.to_dict())
                return self._tick_result(
                    status="no_new_candle",
                    row=row,
                    decision=None,
                    balance=self._current_balance(float(row["close"])),
                )

            decision = self.risk.decide(
                prepared,
                idx,
                self.position,
            )

            # A recoverable execution failure must not discard activation,
            # the tightened stop, or a pending protective exit.
            self.session.update_state(position_risk=self.risk.to_dict())

            for action in decision.actions:
                self._execute_action(action, row)

            balance = self._current_balance(float(row["close"]))
            paper_state = {}
            if self.paper is not None:
                paper_state = {
                    "paper_cash_balance": self.paper.cash_balance,
                    "pending_entry": self.paper.pending_entry,
                }

            self.session.update_state(
                last_processed_open_time=last_open_time,
                balance_quote=balance,
                position=self.position.to_dict() if self.position else None,
                position_risk=self.risk.to_dict(),
                candle_history={
                    "file": str(history.path),
                    "last_ingested_open_time": int(candles.iloc[-1]["open_time"]),
                    "retained_bars": len(candles),
                    "requested_bars": lookback,
                },
                **paper_state,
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
                    "entry_offset": self.entry_policy.offset,
                    "open_time": int(row["open_time"]),
                    "close_time": int(row["close_time"]),
                    "close_price": float(row["close"]),
                    "momentum": decision.momentum,
                    "buy_level": decision.buy_level,
                    "sell_level": decision.sell_level,
                    "signal": decision.signal.value,
                    "position": self.position.to_dict() if self.position else None,
                    "position_risk": self.risk.to_dict(),
                    "balance_quote": balance,
                }
            )

            return self._tick_result(
                status="processed",
                row=row,
                decision=decision,
                balance=balance,
            )

    def _execute_action(
        self,
        action: StrategyAction,
        row: pd.Series,
    ) -> None:
        try:
            self._execute_action_without_risk(action, row)
        finally:
            # Observe every exit and entry separately so same-side re-entry
            # cannot inherit the previous position's trailing state.
            self.risk.sync_position(self.position)
            self.session.update_state(position_risk=self.risk.to_dict())

    def cancel_active_trades(self, reason: str) -> dict[str, Any]:
        try:
            return self._cancel_active_trades_without_risk(reason)
        finally:
            self.risk.sync_position(self.position)
            self.session.update_state(position_risk=self.risk.to_dict())

    def _cancel_active_trades_without_risk(self, reason: str) -> dict[str, Any]:
        self._stop_requested.set()

        with self._lock:
            if self.mode == Mode.MOCK and self.paper:
                canceled_order = self.paper.cancel_pending_entry()
                self.session.update_state(pending_entry=None)
            else:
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

        balance, margin_balance = self.adapter.get_quote_balances(self.rules.quote_asset)
        previous_position = self.position.to_dict() if self.position else None

        # Spot has balances rather than a position endpoint. Session-owned
        # positions are maintained from confirmed executions instead.
        if self.market_type != MarketType.SPOT:
            self.position = self.adapter.get_position(self.symbol)

        self.session.update_state(
            balance_quote=balance,
            margin_balance_quote=margin_balance,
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

    def _persist_paper_state_locked(self, mark_price: float) -> None:
        if self.paper is None:
            return

        self.position = self.paper.position
        self.session.update_state(
            balance_quote=self.paper.equity(mark_price),
            paper_cash_balance=self.paper.cash_balance,
            position=self.position.to_dict() if self.position else None,
            pending_entry=self.paper.pending_entry,
        )

    def _process_paper_pending_entry_locked(
        self,
        candles: pd.DataFrame,
    ) -> None:
        if self.paper is None or self.paper.pending_entry is None:
            return

        submitted_at = int(self.paper.pending_entry["submitted_at"])
        eligible = candles.loc[candles["open_time"] > submitted_at]

        if eligible.empty:
            return

        # Do not silently skip possible fills after an outage exceeding the
        # retained strategy window.
        first_expected_open = submitted_at + 1
        if int(eligible.iloc[0]["open_time"]) > first_expected_open:
            missing = self.adapter.get_historical_klines(
                symbol=self.symbol,
                interval=self.interval,
                start_time=first_expected_open,
                end_time=int(eligible.iloc[0]["open_time"]) - 1,
            )
            eligible = (
                pd.concat([missing, eligible], ignore_index=True)
                .drop_duplicates(subset=["open_time"])
                .sort_values("open_time")
                .reset_index(drop=True)
            )

        expected_open = first_expected_open
        step_ms = interval_to_ms(self.interval)

        for candle in eligible.to_dict(orient="records"):
            if int(candle["open_time"]) != expected_open:
                raise RecoverableExchangeError(
                    "Cannot resolve pending paper entry: "
                    f"missing candle at open_time={expected_open}"
                )

            fill = self.paper.fill_pending_entry(candle)
            if fill is not None:
                self._persist_paper_state_locked(float(candle["close"]))
                metadata = fill["order"]["metadata"]

                self.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "entry",
                        "symbol": self.symbol,
                        "market_type": self.market_type.value,
                        "side": fill["order"]["side"],
                        "qty": fill["qty"],
                        "entry_price": fill["entry_price"],
                        "entry_time": fill["entry_time"],
                        "fee": fill["fee"],
                        "reason": metadata["reason"],
                        "signal_time": metadata["timestamp"],
                        "reference_price": metadata["close_price"],
                        "entry_offset": self.entry_policy.offset,
                        "execution_policy": "mock_offset_limit",
                        "position": fill["position"],
                        "balance_quote": self.paper.equity(float(candle["close"])),
                    }
                )
                return

            expected_open += step_ms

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

    def _execute_action_without_risk(
        self,
        action: StrategyAction,
        row: pd.Series,
    ) -> None:
        if self._stop_requested.is_set():
            return

        price = float(row["close"])
        timestamp = int(row["close_time"])
        expires_at_ms = timestamp + 1 + interval_to_ms(self.interval)

        event_base = {
            "ts": utc_now_iso(),
            "symbol": self.symbol,
            "asset": self.symbol,
            "interval": self.interval,
            "market_type": self.market_type.value,
            "leverage": self.leverage,
            "entry_offset": self.entry_policy.offset,
            "action": action.kind.value,
            "reason": action.reason,
            "signal": action.signal.value,
            "candle_open_time": int(row["open_time"]),
            "candle_close_time": timestamp,
            "price": price,
            "momentum": action.momentum,
            "buy_level": action.buy_level,
            "sell_level": action.sell_level,
        }

        is_entry = action.kind in {
            ActionKind.ENTER_LONG,
            ActionKind.ENTER_SHORT,
        }
        is_exit = action.kind in {
            ActionKind.EXIT_LONG,
            ActionKind.EXIT_SHORT,
        }

        if not is_entry and not is_exit:
            return

        side = (
            PositionSide.LONG
            if action.kind in {ActionKind.ENTER_LONG, ActionKind.EXIT_LONG}
            else PositionSide.SHORT
        )

        if is_entry:
            if self.mode == Mode.LIVE:
                pending = self._active_limit_order
                if (
                    pending is not None
                    and pending.get("policy") == "offset_entry"
                    and pending.get("signal_time") == action.timestamp
                    and pending.get("action") == action.kind.value
                ):
                    return

                self._cancel_active_limit_order_locked(
                    reason="new_entry_signal",
                )
                self._sync_live_state_from_exchange(
                    reason="pre_entry",
                    emit_event=False,
                )

            elif self.paper is not None:
                pending = self.paper.pending_entry
                if (
                    pending is not None
                    and pending["metadata"]["timestamp"] == action.timestamp
                    and pending["metadata"]["kind"] == action.kind.value
                ):
                    return

                cancelled = self.paper.cancel_pending_entry()
                if cancelled is not None:
                    self._persist_paper_state_locked(price)
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "pending_entry_cancelled",
                            "cancellation_reason": "new_entry_signal",
                            "order": cancelled,
                        }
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

            if side == PositionSide.SHORT and self.market_type == MarketType.SPOT:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "spot_market_cannot_open_short",
                    }
                )
                return

            entry_price = (
                self.entry_policy.limit_price(
                    action.close_price,
                    side,
                    self.rules.tick_size,
                )
                if self.entry_policy.offset
                else price
            )
            qty = self._compute_entry_qty(entry_price)

            if qty <= 0:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": "entry_qty_computed_as_zero",
                        "entry_price": entry_price,
                    }
                )
                return

            if self.mode == Mode.MOCK and self.paper:
                if self.entry_policy.offset:
                    order = self.paper.submit_entry_limit(
                        symbol=self.symbol,
                        side=side,
                        qty=qty,
                        price=entry_price,
                        submitted_at=timestamp,
                        metadata=action.to_dict(),
                    )
                    self._persist_paper_state_locked(price)
                    self.session.append_event(
                        {
                            **event_base,
                            "type": "entry_limit_submitted",
                            "execution_policy": "mock_offset_limit",
                            "order": order,
                        }
                    )
                    return

                position, fee = self.paper.open_position(
                    self.symbol,
                    side,
                    qty,
                    price,
                    timestamp,
                )
                self.position = position
                self._persist_paper_state_locked(price)

                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": side.value,
                        "qty": qty,
                        "entry_price": price,
                        "fee": fee,
                        "execution_policy": "mock_immediate",
                        "position": position.to_dict(),
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                if self.entry_policy.offset:
                    self._submit_offset_entry_locked(
                        action=action,
                        side=side,
                        quantity=qty,
                        limit_price=entry_price,
                        event_base=event_base,
                    )
                    return

                execution = self._execute_live_order(
                    side="BUY" if side == PositionSide.LONG else "SELL",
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

                fill_price = execution["avg_price"] or price

                if self.market_type == MarketType.SPOT:
                    self.position = Position(
                        side=side,
                        qty=executed_qty,
                        entry_price=fill_price,
                        entry_time=now_ms(),
                        symbol=self.symbol,
                        market_type=self.market_type,
                    )

                self._sync_live_state_from_exchange(
                    reason=f"post_enter_{side.value}",
                )
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": side.value,
                        "qty": executed_qty,
                        "entry_price": fill_price,
                        "execution": execution,
                        "position": self.position.to_dict() if self.position else None,
                        "balance_quote": self.session.get_state().get("balance_quote"),
                    }
                )
                return

        if self.position is None or self.position.side != side:
            self.session.append_event(
                {
                    **event_base,
                    "type": "ignored",
                    "message": f"no_{side.value}_position_to_exit",
                }
            )
            return

        if self.mode == Mode.MOCK and self.paper:
            qty = self.position.qty
            realized_pnl, fee = self.paper.close_position(price, timestamp)
            self.position = None
            self._persist_paper_state_locked(price)

            self.session.append_event(
                {
                    **event_base,
                    "type": "exit",
                    "side": side.value,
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
                reason=f"{action.reason}_exit_{side.value}",
            )

            if self.position is None or self.position.side != side:
                self.session.append_event(
                    {
                        **event_base,
                        "type": "ignored",
                        "message": f"no_{side.value}_position_to_exit_after_resync",
                    }
                )
                return

            current_position = self.position
            execution = self._execute_live_order(
                side="SELL" if side == PositionSide.LONG else "BUY",
                quantity=current_position.qty,
                fallback_price=price,
                reduce_only=self.market_type != MarketType.SPOT,
                expires_at_ms=expires_at_ms,
                force_market=action.reason
                in {
                    "stop_loss",
                    "trailing_stop_loss",
                },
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
            direction = 1 if side == PositionSide.LONG else -1
            realized_pnl = (
                direction * (fill_price - current_position.entry_price) * executed_qty
            )

            self._apply_spot_exit_locked(executed_qty)
            self._sync_live_state_from_exchange(
                reason=f"post_exit_{side.value}",
            )

            self.session.append_event(
                {
                    **event_base,
                    "type": "exit",
                    "side": side.value,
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

    def _submit_offset_entry_locked(
        self,
        *,
        action: StrategyAction,
        side: PositionSide,
        quantity: float,
        limit_price: float,
        event_base: dict[str, Any],
    ) -> None:
        if self._active_limit_order is not None:
            raise RecoverableExchangeError(
                "Cannot submit while a previous limit order remains unresolved"
            )

        if self._stop_requested.is_set():
            return

        # GTC, not post-only: an already-marketable limit may fill immediately,
        # but can never execute at a worse price than its fixed limit.
        placement = self.adapter.place_limit_order(
            self.symbol,
            "BUY" if side == PositionSide.LONG else "SELL",
            quantity,
            limit_price,
            reduce_only=False,
            post_only=False,
        )

        try:
            order_id = int(placement["orderId"])
            if order_id <= 0:
                raise ValueError("non-positive order ID")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise OrderSubmissionUncertain(
                "Offset limit placement has no valid order ID; "
                "reconcile before resuming"
            ) from exc

        self._set_active_limit_order(
            {
                "policy": "offset_entry",
                "order_id": order_id,
                "side": "BUY" if side == PositionSide.LONG else "SELL",
                "quantity": quantity,
                "reduce_only": False,
                "price": limit_price,
                "entry_offset": self.entry_policy.offset,
                "reference_price": action.close_price,
                "signal_time": action.timestamp,
                "action": action.kind.value,
                "reason": action.reason,
                "accounted_qty": 0.0,
                "accounted_notional": 0.0,
                "placement": placement,
            }
        )

        self.session.append_event(
            {
                **event_base,
                "type": "entry_limit_submitted",
                "execution_policy": "offset_limit_gtc",
                "order_id": order_id,
                "side": side.value,
                "quantity": quantity,
                "limit_price": limit_price,
                "reference_price": action.close_price,
                "placement": placement,
            }
        )

        # Placement itself may already have filled. Querying also avoids treating
        # a submission acknowledgement as proof that the order is still resting.
        self._reconcile_offset_entry_locked(reason="post_submission")

    def _reconcile_offset_entry_locked(
        self,
        *,
        reason: str,
        cancel: bool = False,
    ) -> dict[str, Any] | None:
        pending = self._active_limit_order
        if pending is None or pending.get("policy") != "offset_entry":
            return None

        order = dict(pending)
        order_id = int(order["order_id"])
        state = self.adapter.get_order(self.symbol, order_id)
        cancel_response = None

        if cancel:
            state, cancel_response = self._settle_limit_order_locked(
                order_id,
                known_state=state,
            )

        status = str(state.get("status", "")).upper()
        if status not in self._TERMINAL_ORDER_STATUSES | {
            "NEW",
            "PARTIALLY_FILLED",
            "PENDING_CANCEL",
        }:
            raise OrderSubmissionUncertain(
                f"Offset entry {order_id} has an unknown status: {status or 'UNKNOWN'}"
            )

        try:
            executed_qty = float(state["executedQty"])
            accounted_qty = float(order.get("accounted_qty", 0.0))
            requested_qty = float(order["quantity"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise OrderSubmissionUncertain(
                f"Offset entry {order_id} has an invalid executed quantity"
            ) from exc

        if (
            not math.isfinite(executed_qty)
            or executed_qty < 0
            or executed_qty + _EPSILON < accounted_qty
            or executed_qty > requested_qty + _EPSILON
        ):
            raise OrderSubmissionUncertain(
                f"Offset entry {order_id} reports inconsistent execution quantities"
            )

        delta_qty = max(executed_qty - accounted_qty, 0.0)
        avg_price = None
        cumulative_notional = float(order.get("accounted_notional", 0.0))
        delta_price = None

        if executed_qty > _EPSILON:
            avg_price = self.adapter.parse_fill_price(
                state,
                float(order["price"]),
            )
            if not math.isfinite(avg_price) or avg_price <= 0:
                raise OrderSubmissionUncertain(
                    f"Offset entry {order_id} has an invalid fill price"
                )

            cumulative_notional = executed_qty * avg_price
            if delta_qty > _EPSILON:
                delta_notional = cumulative_notional - float(
                    order.get("accounted_notional", 0.0)
                )
                delta_price = delta_notional / delta_qty

                if not math.isfinite(delta_price) or delta_price <= 0:
                    raise OrderSubmissionUncertain(
                        f"Offset entry {order_id} reports inconsistent fill value"
                    )

        if self.market_type == MarketType.SPOT and delta_qty > _EPSILON:
            if self.position is not None and self.position.side != PositionSide.LONG:
                raise OrderSubmissionUncertain(
                    "A spot entry conflicts with the session position"
                )

            existing_qty = self.position.qty if self.position else 0.0
            existing_value = (
                self.position.qty * self.position.entry_price if self.position else 0.0
            )
            new_qty = existing_qty + delta_qty
            entry_time = (
                self.position.entry_time
                if self.position
                else int(state.get("updateTime") or state.get("time") or now_ms())
            )

            self.position = Position(
                side=PositionSide.LONG,
                qty=new_qty,
                entry_price=(existing_value + delta_qty * float(delta_price)) / new_qty,
                entry_time=entry_time,
                symbol=self.symbol,
                market_type=self.market_type,
            )

        # Update in-memory accounting before any I/O that could fail. A later
        # poll must not apply the same spot execution twice.
        order["accounted_qty"] = executed_qty
        order["accounted_notional"] = cumulative_notional
        order["last_status"] = status
        self._active_limit_order = order

        self.session.update_state(
            active_limit_order=order,
            position=self.position.to_dict() if self.position else None,
        )
        self._sync_live_state_from_exchange(
            reason=f"{reason}_position_sync",
            emit_event=False,
        )

        terminal = status in self._TERMINAL_ORDER_STATUSES
        event = {
            "ts": utc_now_iso(),
            "type": (
                "pending_limit_order_reconciled" if cancel else "entry_limit_status"
            ),
            "reason": reason,
            "symbol": self.symbol,
            "order_id": order_id,
            "side": order["side"],
            "requested_qty": requested_qty,
            "executed_qty": executed_qty,
            "newly_executed_qty": delta_qty,
            "avg_price": avg_price,
            "price": order["price"],
            "reduce_only": False,
            "status": status,
            "cancel_response": cancel_response,
            "final_state": state if terminal else None,
        }

        if delta_qty > _EPSILON:
            self.session.append_event(
                {
                    **event,
                    "type": "entry",
                    "side": (
                        PositionSide.LONG.value
                        if order["side"] == "BUY"
                        else PositionSide.SHORT.value
                    ),
                    "qty": delta_qty,
                    "entry_price": delta_price,
                    "entry_reason": order["reason"],
                    "entry_offset": order["entry_offset"],
                    "signal_time": order["signal_time"],
                    "reference_price": order["reference_price"],
                    "execution_policy": "offset_limit_gtc",
                    "position": self.position.to_dict() if self.position else None,
                    "balance_quote": self.session.get_state().get("balance_quote"),
                }
            )

        if terminal:
            self._set_active_limit_order(None)

        if cancel or terminal:
            self.session.append_event(event)

        return event

    def _apply_spot_exit_locked(self, executed_qty: float) -> None:
        if self.market_type != MarketType.SPOT or self.position is None:
            return

        remaining = self.position.qty - executed_qty
        if remaining < -_EPSILON:
            raise OrderSubmissionUncertain(
                "Spot exit reports more execution than the session position"
            )

        if remaining <= _EPSILON:
            self.position = None
        else:
            self.position.qty = remaining

        self.session.update_state(
            position=self.position.to_dict() if self.position else None,
        )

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

        if self._active_limit_order.get("policy") == "offset_entry":
            return self._reconcile_offset_entry_locked(
                reason=reason,
                cancel=True,
            )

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
            self._persist_paper_state_locked(exit_price)

            return {
                "exit_price": exit_price,
                "balance_quote": self.paper.equity(exit_price),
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
            direction = 1 if position.side == PositionSide.LONG else -1
            realized_pnl = (
                direction * (fill_price - position.entry_price) * executed_qty
            )

            self._apply_spot_exit_locked(executed_qty)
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
