from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np

from ..config import AppConfig
from ..exchange.base import ExchangeAdapter
from ..execution.entry_policy import EntryPolicy
from ..execution.paper_broker import PaperBroker
from ..execution.position_risk import PositionRiskManager, TrailingStopLoss
from ..models import ActionKind, MarketType, Position, PositionSide, SizingSpec
from ..storage.session_store import SessionStore
from ..strategies.base import Strategy
from ..utils import (
    interval_to_ms,
    normalize_interval,
    now_ms,
    parse_date_input_to_ms,
    utc_now_iso,
)


class Backtester:
    def __init__(
        self,
        config: AppConfig,
        adapter: ExchangeAdapter,
        strategy: Strategy,
        market_type: MarketType,
        session_store: SessionStore | None = None,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self.strategy = strategy
        self.market_type = market_type
        self.session = session_store

    def run(
        self,
        symbol: str,
        interval: str,
        sizing: SizingSpec,
        start_date: str | date | datetime | float | None = None,
        end_date: str | date | datetime | float | None = None,
        initial_balance: float | None = None,
        fee_bps: float | None = None,
        leverage: int = 1,
        entry_offset: float = 0.0,
        trailing_stop_loss: TrailingStopLoss | None = None,
    ) -> dict:
        """Simulate closed candles wholly inside the requested UTC range.

        Date-only end values include that day. Earlier candles may initialize
        indicators but cannot generate trades. Raise RuntimeError if there is
        no history or no closed candle in range.
        """
        entry_policy = EntryPolicy(entry_offset)
        risk = PositionRiskManager(trailing_stop_loss, self.strategy)
        interval = normalize_interval(interval)
        step_ms = interval_to_ms(interval)

        if step_ms <= 0:
            raise ValueError("interval must have a positive duration")

        start_time = parse_date_input_to_ms(start_date, end_of_day=False)
        end_time = parse_date_input_to_ms(end_date, end_of_day=True)

        if self.market_type == MarketType.SPOT and leverage != 1:
            raise ValueError("leverage only applies to futures")

        if start_time is not None and end_time is not None and start_time > end_time:
            raise ValueError("start_date must be less than or equal to end_date")

        fee_bps = self.config.fee_bps if fee_bps is None else fee_bps
        initial_balance = (
            self.config.mock_initial_balance
            if initial_balance is None
            else initial_balance
        )

        history_bars = max(
            self.strategy.warmup_bars(),
            self.strategy.lookback_bars(interval) - 1,
        )
        fetch_start = (
            max(
                0,
                (start_time // step_ms) * step_ms - history_bars * step_ms,
            )
            if start_time is not None
            else None
        )
        available_end = now_ms() - 1
        fetch_end = available_end if end_time is None else min(end_time, available_end)

        rules = self.adapter.get_symbol_rules(symbol)
        df = self.adapter.get_historical_klines(
            symbol=symbol,
            interval=interval,
            start_time=fetch_start,
            end_time=fetch_end,
        )

        if not df.empty:
            df = df.loc[df["close_time"] <= fetch_end].reset_index(drop=True)

        if df.empty:
            raise RuntimeError(
                f"No historical data found for symbol={symbol}, interval={interval}, "
                f"start_date={start_date}, end_date={end_date}"
            )

        prepared = self.strategy.prepare(df)
        in_range = prepared["close_time"].to_numpy() <= fetch_end
        if start_time is not None:
            in_range &= prepared["open_time"].to_numpy() >= start_time

        trading_indices = np.flatnonzero(in_range)
        if len(trading_indices) == 0:
            raise RuntimeError(
                f"No closed candles in requested range for symbol={symbol}, "
                f"interval={interval}, start_date={start_date}, end_date={end_date}"
            )

        broker = PaperBroker(
            self.market_type,
            initial_balance=initial_balance,
            fee_bps=fee_bps,
        )

        trades: list[dict] = []
        open_trade: dict | None = None
        equity_curve: list[dict] = []

        def entry_trade(
            position: Position,
            fee: float,
            metadata: dict[str, Any],
        ) -> dict[str, Any]:
            return {
                "symbol": symbol,
                "asset": symbol,
                "market_type": self.market_type.value,
                "side": position.side.value,
                "entry_time": position.entry_time,
                "entry_price": position.entry_price,
                "entry_reason": metadata["reason"],
                "qty": position.qty,
                "leverage": leverage,
                "entry_offset": entry_policy.offset,
                "signal_time": metadata["timestamp"],
                "reference_price": metadata["close_price"],
                "momentum": metadata["momentum"],
                "buy_level": metadata["buy_level"],
                "sell_level": metadata["sell_level"],
                "open_fee": fee,
            }

        for idx in trading_indices:
            row = prepared.iloc[int(idx)]
            close_price = float(row["close"])
            timestamp = int(row["close_time"])

            fill = broker.fill_pending_entry(row.to_dict())
            if fill is not None:
                assert broker.position is not None
                open_trade = entry_trade(
                    broker.position,
                    fill["fee"],
                    fill["order"]["metadata"],
                )
                risk.sync_position(broker.position)

            equity_curve.append(
                {
                    "open_time": int(row["open_time"]),
                    "close_time": timestamp,
                    "equity": broker.equity(close_price),
                }
            )

            if idx < self.strategy.warmup_bars():
                continue

            decision = risk.decide(
                prepared,
                int(idx),
                broker.position,
            )

            for action in decision.actions:
                if action.kind in (ActionKind.ENTER_LONG, ActionKind.ENTER_SHORT):
                    broker.cancel_pending_entry()

                    if broker.position is not None:
                        continue

                    side = (
                        PositionSide.LONG
                        if action.kind == ActionKind.ENTER_LONG
                        else PositionSide.SHORT
                    )
                    if (
                        side == PositionSide.SHORT
                        and self.market_type == MarketType.SPOT
                    ):
                        continue

                    entry_price = (
                        entry_policy.limit_price(
                            action.close_price,
                            side,
                            rules.tick_size,
                        )
                        if entry_policy.offset
                        else close_price
                    )

                    qty = broker.size_qty(
                        entry_price,
                        sizing,
                        rules,
                        leverage=leverage,
                    )
                    notional = qty * entry_price

                    if (
                        qty <= 0
                        or (rules.min_qty and qty < rules.min_qty)
                        or (rules.min_notional and notional < rules.min_notional)
                    ):
                        continue

                    metadata = action.to_dict()

                    if entry_policy.offset:
                        broker.submit_entry_limit(
                            symbol=symbol,
                            side=side,
                            qty=qty,
                            price=entry_price,
                            submitted_at=timestamp,
                            metadata=metadata,
                        )
                        continue

                    position, fee = broker.open_position(
                        symbol,
                        side,
                        qty,
                        entry_price,
                        timestamp,
                    )
                    open_trade = entry_trade(position, fee, metadata)
                    risk.sync_position(broker.position)

                elif action.kind in (ActionKind.EXIT_LONG, ActionKind.EXIT_SHORT):
                    if broker.position is None or open_trade is None:
                        continue

                    expected_side = (
                        PositionSide.LONG
                        if action.kind == ActionKind.EXIT_LONG
                        else PositionSide.SHORT
                    )
                    if broker.position.side != expected_side:
                        continue

                    exit_risk = risk.to_dict()
                    realized_pnl, close_fee = broker.close_position(
                        close_price,
                        timestamp,
                    )
                    trades.append(
                        {
                            **open_trade,
                            "exit_time": timestamp,
                            "exit_price": close_price,
                            "close_fee": close_fee,
                            "realized_pnl": realized_pnl,
                            "exit_reason": action.reason,
                            "position_risk_at_exit": exit_risk,
                            "balance_after_trade": broker.cash_balance,
                        }
                    )
                    open_trade = None
                    risk.sync_position(None)

        first_row = prepared.iloc[int(trading_indices[0])]
        last_row = prepared.iloc[int(trading_indices[-1])]
        final_mark = float(last_row["close"])

        summary = {
            "symbol": symbol,
            "asset": symbol,
            "market_type": self.market_type.value,
            "interval": interval,
            "strategy": self.strategy.name,
            "entry_offset": entry_policy.offset,
            "trailing_stop_loss": (
                trailing_stop_loss.to_dict() if trailing_stop_loss else None
            ),
            "position_risk": risk.to_dict(),
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "leverage": leverage,
            "resolved_start_time": int(first_row["open_time"]),
            "resolved_end_time": int(last_row["close_time"]),
            "initial_balance": initial_balance,
            "final_cash_balance": broker.cash_balance,
            "final_equity": broker.equity(final_mark),
            "open_position": broker.position.to_dict() if broker.position else None,
            "pending_entry": broker.pending_entry,
            "num_closed_trades": len(trades),
            "win_rate": (
                sum(1 for trade in trades if trade["realized_pnl"] > 0) / len(trades)
                if trades
                else 0.0
            ),
            "trades": trades,
            "equity_curve": equity_curve,
        }

        if self.session:
            self.session.update_state(
                entry_offset=entry_policy.offset,
                balance_quote=broker.equity(final_mark),
                paper_cash_balance=broker.cash_balance,
                position=broker.position.to_dict() if broker.position else None,
                pending_entry=broker.pending_entry,
                position_risk=risk.to_dict(),
            )
            self.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "backtest_complete",
                    "summary": {
                        key: value
                        for key, value in summary.items()
                        if key not in {"trades", "equity_curve"}
                    },
                }
            )

        return summary
