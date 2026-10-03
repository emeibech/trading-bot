from __future__ import annotations

import logging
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

from .dashboard_view import DashboardSection, build_dashboard_view
from .html_dashboard import render_dashboard_page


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

    def clear_snapshot(self) -> None:
        """Forget a session that failed before its trading thread started."""
        with self._state_lock:
            self._snapshot = {}
            self._activity.clear()

    def render_html(self, *, bg: str | None = None) -> str:
        """Render cached state without exchange/storage I/O or session locks."""
        with self._state_lock:
            snapshot = deepcopy(self._snapshot)
            activity = list(self._activity)

        if not snapshot.get("session", {}).get("active"):
            return render_dashboard_page(None, bg=bg)

        # Redact the copied snapshot, preserving private terminal/log details.
        if snapshot["session"].get("last_error"):
            snapshot["session"]["last_error"] = (
                "Session error. Details are available in the private service logs."
            )

        try:
            view = build_dashboard_view(snapshot, activity)
            return render_dashboard_page(view, bg=bg)
        except Exception:
            logging.getLogger(__name__).exception("Could not render HTML dashboard")
            return render_dashboard_page(
                None,
                bg=bg,
                message="Dashboard temporarily unavailable.",
            )

    def _render_snapshot(
        self,
        snapshot: dict[str, Any],
        activity: list[tuple[str, str, str]],
        *,
        width: int,
    ):
        view = build_dashboard_view(snapshot, activity)

        header = Text(view.title, style="bold cyan")
        header.append(
            f"  {view.status}",
            style=f"bold {view.status_style}",
        )
        header_panel = Panel(
            Group(
                header,
                Text(view.subtitle, style="dim"),
            ),
            border_style=view.status_style,
        )

        position_panel, strategy_panel, health_panel = (
            self._section_panel(section) for section in view.sections
        )

        if width >= 110:
            main = Columns(
                [position_panel, strategy_panel],
                equal=True,
                expand=True,
            )
        else:
            main = Group(position_panel, strategy_panel)

        activity_table = Table.grid(padding=(0, 2))
        activity_table.add_column(style="dim", no_wrap=True)
        activity_table.add_column()

        for timestamp, message, style in view.activity:
            activity_table.add_row(
                Text(timestamp),
                Text(message, style=style),
            )

        return Group(
            header_panel,
            main,
            health_panel,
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

    @staticmethod
    def _section_panel(section: DashboardSection) -> Panel:
        table = Table.grid(padding=(0, 2), expand=True)
        table.add_column(style="dim", ratio=1)
        table.add_column(ratio=2, overflow="fold")

        for row in section.rows:
            table.add_row(
                Text(row.label),
                Text(row.value, style=row.style),
            )

        return Panel(
            table,
            title=section.title,
            border_style=section.style,
        )

    def _render(self):
        with self._state_lock:
            snapshot = deepcopy(self._snapshot)
            activity = list(self._activity)

        return self._render_snapshot(
            snapshot,
            activity,
            width=self._console.size.width,
        )
