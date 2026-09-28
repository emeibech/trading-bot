from __future__ import annotations

from datetime import date, datetime

from ..config import AppConfig
from ..exchange.base import ExchangeAdapter
from ..execution.paper_broker import PaperBroker
from ..models import ActionKind, MarketType, PositionSide, SizingSpec
from ..storage.session_store import SessionStore
from ..strategies.base import Strategy
from ..utils import normalize_interval, parse_date_input_to_ms, utc_now_iso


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
    ) -> dict:
        interval = normalize_interval(interval)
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

        rules = self.adapter.get_symbol_rules(symbol)
        df = self.adapter.get_historical_klines(
            symbol=symbol,
            interval=interval,
            start_time=start_time,
            end_time=end_time,
        )
        if df.empty:
            raise RuntimeError(
                f"No historical data found for symbol={symbol}, interval={interval}, "
                f"start_date={start_date}, end_date={end_date}"
            )

        prepared = self.strategy.prepare(df)
        broker = PaperBroker(
            self.market_type, initial_balance=initial_balance, fee_bps=fee_bps
        )

        trades: list[dict] = []
        open_trade: dict | None = None
        equity_curve: list[dict] = []

        for idx in range(len(prepared)):
            row = prepared.iloc[idx]
            close_price = float(row["close"])

            equity_curve.append(
                {
                    "open_time": int(row["open_time"]),
                    "close_time": int(row["close_time"]),
                    "equity": broker.equity(close_price),
                }
            )

            if idx < self.strategy.warmup_bars():
                continue

            decision = self.strategy.decide(prepared, idx, broker.position)

            for action in decision.actions:
                ts = int(row["close_time"])

                if action.kind == ActionKind.ENTER_LONG:
                    qty = broker.size_qty(close_price, sizing, rules, leverage=leverage)
                    notional = qty * close_price
                    if (
                        qty <= 0
                        or (rules.min_qty and qty < rules.min_qty)
                        or (rules.min_notional and notional < rules.min_notional)
                    ):
                        continue

                    _, fee = broker.open_position(
                        symbol, PositionSide.LONG, qty, close_price, ts
                    )
                    open_trade = {
                        "symbol": symbol,
                        "asset": symbol,
                        "market_type": self.market_type.value,
                        "side": "long",
                        "entry_time": ts,
                        "entry_price": close_price,
                        "qty": qty,
                        "leverage": leverage,
                        "momentum": decision.momentum,
                        "buy_level": decision.buy_level,
                        "sell_level": decision.sell_level,
                        "open_fee": fee,
                    }

                elif action.kind == ActionKind.ENTER_SHORT:
                    if self.market_type == MarketType.SPOT:
                        continue

                    qty = broker.size_qty(close_price, sizing, rules, leverage=leverage)
                    notional = qty * close_price
                    if (
                        qty <= 0
                        or (rules.min_qty and qty < rules.min_qty)
                        or (rules.min_notional and notional < rules.min_notional)
                    ):
                        continue

                    _, fee = broker.open_position(
                        symbol, PositionSide.SHORT, qty, close_price, ts
                    )
                    open_trade = {
                        "symbol": symbol,
                        "asset": symbol,
                        "market_type": self.market_type.value,
                        "side": "short",
                        "entry_time": ts,
                        "entry_price": close_price,
                        "qty": qty,
                        "leverage": leverage,
                        "momentum": decision.momentum,
                        "buy_level": decision.buy_level,
                        "sell_level": decision.sell_level,
                        "open_fee": fee,
                    }

                elif action.kind in (ActionKind.EXIT_LONG, ActionKind.EXIT_SHORT):
                    if broker.position is None or open_trade is None:
                        continue

                    realized_pnl, close_fee = broker.close_position(close_price, ts)
                    trades.append(
                        {
                            **open_trade,
                            "exit_time": ts,
                            "exit_price": close_price,
                            "close_fee": close_fee,
                            "realized_pnl": realized_pnl,
                            "exit_reason": action.reason,
                            "balance_after_trade": broker.cash_balance,
                        }
                    )
                    open_trade = None

        final_mark = float(prepared.iloc[-1]["close"])
        summary = {
            "symbol": symbol,
            "asset": symbol,
            "market_type": self.market_type.value,
            "interval": interval,
            "strategy": self.strategy.name,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "leverage": leverage,
            "resolved_start_time": int(prepared.iloc[0]["open_time"]),
            "resolved_end_time": int(prepared.iloc[-1]["close_time"]),
            "initial_balance": initial_balance,
            "final_cash_balance": broker.cash_balance,
            "final_equity": broker.equity(final_mark),
            "open_position": broker.position.to_dict() if broker.position else None,
            "num_closed_trades": len(trades),
            "win_rate": (sum(1 for t in trades if t["realized_pnl"] > 0) / len(trades))
            if trades
            else 0.0,
            "trades": trades,
            "equity_curve": equity_curve,
        }

        if self.session:
            self.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "backtest_complete",
                    "summary": {
                        k: v
                        for k, v in summary.items()
                        if k not in {"trades", "equity_curve"}
                    },
                }
            )

        return summary
