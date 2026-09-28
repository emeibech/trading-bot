from __future__ import annotations

import threading
from typing import Any

import pandas as pd

from ..config import AppConfig
from ..exchange.base import ExchangeAdapter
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
from ..utils import normalize_interval, now_ms, utc_now_iso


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

            balance = self.adapter.get_quote_balance(self.rules.quote_asset)
            self.session.update_state(balance_quote=balance)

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

    def cancel_active_position(self, reason: str) -> dict[str, Any]:
        with self._lock:
            state = self.session.get_state()
            prior_position = self.position.to_dict() if self.position else None

            if self.position is None:
                balance = state.get("balance_quote")
                result = {
                    "closed_position": False,
                    "reason": reason,
                    "position": None,
                    "balance_quote": balance,
                }
                self.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "session_cancelled",
                        "reason": reason,
                        "closed_position": False,
                        "position": None,
                        "balance_quote": balance,
                    }
                )
                return result

            exit_price = self.adapter.get_last_price(self.symbol)
            exit_time = now_ms()
            action_kind = (
                ActionKind.EXIT_LONG
                if self.position.side == PositionSide.LONG
                else ActionKind.EXIT_SHORT
            )
            action = StrategyAction(
                kind=action_kind,
                reason=reason,
                signal=Signal.HOLD,
                timestamp=exit_time,
                close_price=exit_price,
                momentum=None,
                buy_level=None,
                sell_level=None,
            )
            row = pd.Series(
                {
                    "open_time": exit_time,
                    "close_time": exit_time,
                    "close": exit_price,
                }
            )
            self._execute_action(action, row)

            balance = self._current_balance(exit_price)
            self.session.update_state(
                balance_quote=balance,
                position=None,
            )
            result = {
                "closed_position": True,
                "reason": reason,
                "closed_at": exit_time,
                "exit_price": exit_price,
                "prior_position": prior_position,
                "balance_quote": balance,
            }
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
            }

        return {
            "status": status,
            "mode": self.mode.value,
            "market_type": self.market_type.value,
            "symbol": self.symbol,
            "interval": self.interval,
            "strategy_name": self.strategy.name,
            "leverage": self.leverage,
            "candle": candle,
            "signal": decision.signal.value if decision else None,
            "actions": [action.to_dict() for action in decision.actions]
            if decision
            else [],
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
                        "position": self.position.to_dict(),
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                resp = self.adapter.place_market_order(
                    self.symbol, "BUY", qty, reduce_only=False
                )
                fill_price = self.adapter.parse_fill_price(resp, price)
                self.position = Position(
                    side=PositionSide.LONG,
                    qty=float(resp.get("executedQty", qty)),
                    entry_price=fill_price,
                    entry_time=int(row["close_time"]),
                    symbol=self.symbol,
                    market_type=self.market_type,
                )
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": "long",
                        "qty": self.position.qty,
                        "entry_price": fill_price,
                        "exchange_response": resp,
                        "position": self.position.to_dict(),
                        "balance_quote": self.adapter.get_quote_balance(
                            self.rules.quote_asset
                        ),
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
                        "position": self.position.to_dict(),
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                resp = self.adapter.place_market_order(
                    self.symbol, "SELL", qty, reduce_only=False
                )
                fill_price = self.adapter.parse_fill_price(resp, price)
                executed_qty = float(resp.get("executedQty", qty) or qty)
                self.position = Position(
                    side=PositionSide.SHORT,
                    qty=executed_qty,
                    entry_price=fill_price,
                    entry_time=int(row["close_time"]),
                    symbol=self.symbol,
                    market_type=self.market_type,
                )
                self.session.append_event(
                    {
                        **event_base,
                        "type": "entry",
                        "side": "short",
                        "qty": executed_qty,
                        "entry_price": fill_price,
                        "exchange_response": resp,
                        "position": self.position.to_dict(),
                        "balance_quote": self.adapter.get_quote_balance(
                            self.rules.quote_asset
                        ),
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

            qty = self.position.qty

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
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                resp = self.adapter.place_market_order(
                    self.symbol,
                    "SELL",
                    qty,
                    reduce_only=(self.market_type != MarketType.SPOT),
                )
                fill_price = self.adapter.parse_fill_price(resp, price)
                realized_pnl = (fill_price - self.position.entry_price) * qty
                self.position = None
                self.session.append_event(
                    {
                        **event_base,
                        "type": "exit",
                        "side": "long",
                        "qty": qty,
                        "exit_price": fill_price,
                        "realized_pnl": realized_pnl,
                        "exchange_response": resp,
                        "balance_quote": self.adapter.get_quote_balance(
                            self.rules.quote_asset
                        ),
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

            qty = self.position.qty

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
                        "balance_quote": self.paper.equity(price),
                    }
                )
                return

            if self.mode == Mode.LIVE:
                resp = self.adapter.place_market_order(
                    self.symbol, "BUY", qty, reduce_only=True
                )
                fill_price = self.adapter.parse_fill_price(resp, price)
                realized_pnl = (self.position.entry_price - fill_price) * qty
                self.position = None
                self.session.append_event(
                    {
                        **event_base,
                        "type": "exit",
                        "side": "short",
                        "qty": qty,
                        "exit_price": fill_price,
                        "realized_pnl": realized_pnl,
                        "exchange_response": resp,
                        "balance_quote": self.adapter.get_quote_balance(
                            self.rules.quote_asset
                        ),
                    }
                )
                return
