from __future__ import annotations

import logging
import math
import threading
from collections import deque
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..utils import seconds_until_next_interval_boundary


class TradingDashboard:
    """
    Renders trading snapshots without performing exchange or storage I/O.

    Interactive terminals get an updating display. Redirected output gets
    one readable snapshot per update.
    """

    def __init__(self) -> None:
        self._console = Console(stderr=True)
        self._state_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._snapshot: dict[str, Any] = {}
        self._activity: deque[tuple[str, str, str]] = deque(maxlen=5)
        self._live: Live | None = None

        self._configure_application_logging()

    def start(self, snapshot: dict[str, Any]) -> None:
        with self._lifecycle_lock:
            if self._live is not None:
                self._live.stop()
                self._live = None

            with self._state_lock:
                self._snapshot = {}
                self._activity.clear()
                self._store_snapshot(snapshot)

            if self._console.is_terminal:
                self._live = Live(
                    console=self._console,
                    get_renderable=self._render_safe,
                    refresh_per_second=1,
                    screen=False,
                    transient=False,
                    redirect_stdout=True,
                    redirect_stderr=True,
                    vertical_overflow="ellipsis",
                )
                self._live.start(refresh=True)
            else:
                self._console.print(self._render_safe())

    def update(self, snapshot: dict[str, Any]) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                self._store_snapshot(snapshot)

            # Do not hold the state lock while calling Live. Its refresh
            # thread calls back into the renderer and needs that lock.
            if self._live is not None:
                self._live.update(self._render_safe(), refresh=True)
            else:
                self._console.print(self._render_safe())

    def stop(self, snapshot: dict[str, Any]) -> None:
        with self._lifecycle_lock:
            self.update(snapshot)

            if self._live is not None:
                self._live.stop()
                self._live = None

    def _configure_application_logging(self) -> None:
        application_name = __name__.split(".trading_algo", 1)[0]
        application_logger = logging.getLogger(application_name)

        # Own the application's console output, but preserve file handlers.
        for handler in list(application_logger.handlers):
            if isinstance(handler, RichHandler) or (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
            ):
                application_logger.removeHandler(handler)

        application_logger.addHandler(
            RichHandler(
                console=self._console,
                show_path=False,
                rich_tracebacks=True,
                tracebacks_show_locals=False,
                markup=False,
            )
        )
        application_logger.setLevel(logging.INFO)
        application_logger.propagate = False

    def _store_snapshot(self, snapshot: dict[str, Any]) -> None:
        previous = self._snapshot
        current = deepcopy(snapshot)

        session = current.get("session", {})
        previous_session = previous.get("session", {})
        tick = current.get("tick", {})
        previous_tick = previous.get("tick", {})

        now = datetime.now(UTC).strftime("%H:%M:%S")

        status = session.get("status", "running")
        if status != previous_session.get("status"):
            style = "red" if status == "failed" else "cyan"
            self._activity.append((now, f"Session {status}", style))

        failed_ticks = session.get("consecutive_failed_ticks", 0)
        if failed_ticks != previous_session.get("consecutive_failed_ticks", 0):
            if failed_ticks:
                self._activity.append(
                    (
                        now,
                        f"Exchange unavailable; failed ticks {failed_ticks}/3",
                        "yellow",
                    )
                )
            else:
                self._activity.append((now, "Exchange connection recovered", "green"))

        if tick.get("observed_at") and (
            tick.get("observed_at") != previous_tick.get("observed_at")
        ):
            actions = ", ".join(action["kind"] for action in tick.get("actions", []))
            message = f"Signal: {tick.get('signal') or '—'}"
            if actions:
                message += f"; proposed actions: {actions}"
            self._activity.append((now, message, "white"))

        self._snapshot = current

    def _render_safe(self):
        try:
            return self._render()
        except Exception as exc:  # noqa: BLE001
            # Presentation failures must not terminate trading.
            return Panel(
                Text(f"Dashboard rendering failed: {exc}", style="red"),
                title="Trading dashboard",
                border_style="red",
            )

    def _render(self):
        with self._state_lock:
            snapshot = deepcopy(self._snapshot)
            activity = list(self._activity)

        session = snapshot.get("session", {})
        tick = snapshot.get("tick", {})
        position = snapshot.get("position")
        candle = tick.get("candle") or {}
        quote_asset = snapshot.get("quote_asset", "")

        failed_ticks = session.get("consecutive_failed_ticks", 0)
        status = session.get("status", "running")
        display_status = (
            "recovering" if status == "running" and failed_ticks else status
        )

        status_style = {
            "running": "green",
            "recovering": "yellow",
            "stopping": "yellow",
            "cancelled": "dim",
            "failed": "red",
        }.get(display_status, "white")

        header = Text()
        header.append(
            f"{session.get('symbol', '—')}  ",
            style="bold cyan",
        )
        header.append(
            f"{str(session.get('mode', '—')).upper()}  "
            f"{session.get('interval', '—')}  "
            f"configured leverage {session.get('leverage', '—')}x  ",
        )
        header.append(display_status.upper(), style=f"bold {status_style}")

        header_panel = Panel(
            Group(
                header,
                Text(
                    f"Strategy: {session.get('strategy_name', '—')}  |  "
                    f"Market: {session.get('market_type', '—')}",
                    style="dim",
                ),
            ),
            border_style=status_style,
        )

        position_panel = self._position_panel(
            position=position,
            candle=candle,
            mode=session.get("mode"),
            quote_asset=quote_asset,
        )
        strategy_panel = self._strategy_panel(
            snapshot=snapshot,
            tick=tick,
            position=position,
        )

        if self._console.size.width >= 110:
            main = Columns(
                [position_panel, strategy_panel],
                equal=True,
                expand=True,
            )
        else:
            main = Group(position_panel, strategy_panel)

        health = self._table()
        balance = tick.get("balance_quote")
        if balance is None:
            balance = session.get("state", {}).get("balance_quote")

        balance_label = (
            "Available quote balance"
            if session.get("mode") == "live"
            else "Paper equity"
        )
        self._row(
            health,
            balance_label,
            f"{self._number(balance, 4)} {quote_asset}",
        )
        self._row(health, "Last tick", tick.get("status", "waiting"))
        self._row(
            health,
            "Snapshot observed",
            tick.get("observed_at") or session.get("started_at", "—"),
        )
        self._row(
            health,
            "Snapshot age",
            self._snapshot_age(tick.get("observed_at")),
        )
        self._row(
            health,
            "Candle closed (UTC)",
            self._timestamp(candle.get("close_time")),
        )
        self._row(
            health,
            "Candle O / H / L / C",
            " / ".join(
                self._number(candle.get(key), 4)
                for key in ("open", "high", "low", "close_price")
            ),
        )
        self._row(health, "Candle volume", self._number(candle.get("volume"), 4))
        self._row(
            health,
            "Failed ticks",
            f"{failed_ticks}/3",
            "yellow" if failed_ticks else "green",
        )
        self._row(
            health,
            "Request retries",
            str(session.get("exchange_req_max_retries", 5)),
        )

        if status == "running":
            wait_seconds = seconds_until_next_interval_boundary(session["interval"]) + 2
            self._row(
                health,
                "Next scheduled candle poll",
                f"~{int(wait_seconds)} seconds",
            )

        if session.get("last_error"):
            self._row(health, "Last error", session["last_error"], "red")

        activity_table = Table.grid(padding=(0, 2))
        activity_table.add_column(style="dim", no_wrap=True)
        activity_table.add_column()

        for timestamp, message, style in activity:
            activity_table.add_row(
                Text(timestamp),
                Text(message, style=style),
            )

        return Group(
            header_panel,
            main,
            Panel(health, title="Market / session health", border_style="blue"),
            Panel(
                activity_table,
                title="Recent activity · UTC",
                border_style="dim",
            ),
            Text(
                "Market metrics refresh on candle ticks. UI refresh is "
                "display-only. Missing targets are unavailable, not zero.",
                style="dim",
            ),
        )

    def _position_panel(
        self,
        *,
        position: dict[str, Any] | None,
        candle: dict[str, Any],
        mode: str | None,
        quote_asset: str,
    ) -> Panel:
        table = self._table()

        if position is None:
            self._row(table, "Position", "FLAT", "bold cyan")
            self._row(table, "Unrealized PnL", f"0.0000 {quote_asset}")
            self._row(
                table,
                "Last closed price",
                self._number(candle.get("close_price"), 4),
            )
            return Panel(table, title="Position", border_style="cyan")

        side = position["side"]
        side_style = "green" if side == "long" else "red"

        price = position.get("mark_price")
        pnl = position.get("unrealized_pnl")

        if mode == "live" and pnl is not None:
            pnl_source = "Binance position snapshot"
            price_label = "Binance mark price"
        else:
            price = candle.get("close_price")
            pnl_source = "Estimate at last candle close"
            price_label = "Last closed price"

            if price is not None:
                direction = 1 if side == "long" else -1
                pnl = direction * (price - position["entry_price"]) * position["qty"]
            else:
                pnl = None

        pnl_style = "dim" if pnl is None else "green" if pnl >= 0 else "red"

        self._row(table, "Position", side.upper(), f"bold {side_style}")
        self._row(table, "Quantity", self._number(position["qty"], 8))
        self._row(table, "Entry price", self._number(position["entry_price"], 4))
        self._row(table, price_label, self._number(price, 4))
        self._row(
            table,
            "Unrealized PnL",
            f"{self._number(pnl, 4, signed=True)} {quote_asset}",
            f"bold {pnl_style}",
        )
        self._row(table, "PnL source", pnl_source)
        self._row(
            table,
            "Position notional",
            (
                f"{self._number(position['qty'] * price, 4)} {quote_asset}"
                if price is not None
                else "—"
            ),
        )

        liquidation_price = position.get("liquidation_price")
        self._row(
            table,
            "Liquidation price",
            self._number(
                liquidation_price
                if liquidation_price and liquidation_price > 0
                else None,
                4,
            ),
        )
        self._row(
            table,
            "Position metrics observed",
            self._timestamp(position.get("observed_at_ms")),
        )

        return Panel(
            table,
            title="Position",
            border_style=side_style,
        )

    def _strategy_panel(
        self,
        *,
        snapshot: dict[str, Any],
        tick: dict[str, Any],
        position: dict[str, Any] | None,
    ) -> Panel:
        table = self._table()

        signal = tick.get("signal") or "—"
        signal_style = {
            "buy": "green",
            "sell": "red",
            "hold": "dim",
        }.get(signal, "white")

        self._row(table, "Signal", signal.upper(), signal_style)
        self._row(table, "Momentum", self._number(tick.get("momentum"), 6))
        self._row(
            table,
            "Long entry momentum target",
            self._number(tick.get("buy_level"), 6),
            "green",
        )
        self._row(
            table,
            "Short entry momentum target",
            self._number(tick.get("sell_level"), 6),
            "red",
        )

        stop_price = None
        take_price = None

        if position is not None:
            side = position["side"]
            exit_target = (
                tick.get("sell_level") if side == "long" else tick.get("buy_level")
            )
            self._row(
                table,
                "Exit / reversal momentum target",
                self._number(exit_target, 6),
            )

            direction = 1 if side == "long" else -1
            entry_price = position["entry_price"]
            stop_pct = snapshot.get("stop_loss_pct")
            take_pct = snapshot.get("take_profit_pct")

            if stop_pct is not None and stop_pct > 0:
                stop_price = entry_price * (1 - direction * stop_pct)

            if take_pct is not None and take_pct > 0:
                take_price = entry_price * (1 + direction * take_pct)

        self._row(
            table,
            "Configured stop price",
            self._number(stop_price, 4),
            "yellow",
        )
        self._row(
            table,
            "Configured take-profit price",
            self._number(take_price, 4),
            "green",
        )

        self._row(
            table,
            "Threshold note",
            "Targets are dynamic. Crossing and position rules still apply.",
        )

        return Panel(
            table,
            title="Strategy targets",
            border_style="magenta",
        )

    @staticmethod
    def _table() -> Table:
        table = Table.grid(padding=(0, 2), expand=True)
        table.add_column(style="dim", ratio=1)
        table.add_column(ratio=2, overflow="fold")
        return table

    @staticmethod
    def _row(
        table: Table,
        label: str,
        value: Any,
        style: str = "",
    ) -> None:
        table.add_row(
            Text(label),
            Text(str(value), style=style),
        )

    @staticmethod
    def _number(
        value: Any,
        decimals: int = 4,
        *,
        signed: bool = False,
    ) -> str:
        if value is None:
            return "—"

        number = float(value)
        if not math.isfinite(number):
            return "—"

        sign = "+" if signed else ""
        return format(number, f"{sign},.{decimals}f")

    @staticmethod
    def _timestamp(timestamp_ms: int | None) -> str:
        if timestamp_ms is None:
            return "—"

        return datetime.fromtimestamp(
            timestamp_ms / 1000,
            tz=UTC,
        ).strftime("%Y-%m-%d %H:%M:%S UTC")

    @staticmethod
    def _snapshot_age(observed_at: str | None) -> str:
        if not observed_at:
            return "—"

        timestamp = datetime.fromisoformat(observed_at)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)

        age_seconds = max(
            int((datetime.now(UTC) - timestamp).total_seconds()),
            0,
        )
        minutes, seconds = divmod(age_seconds, 60)
        return f"{minutes}m {seconds}s"
