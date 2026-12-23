from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..exchange.errors import OrderSubmissionUncertain, RecoverableExchangeError
from ..models import Mode
from ..utils import (
    SESSION_TICK_GRACE_SECONDS,
    seconds_until_next_interval_boundary,
    utc_now_iso,
)
from .html_dashboard import TradingDashboard
from .orchestrator import TradeOrchestrator

logger = logging.getLogger(__name__)

_THREAD_JOIN_TIMEOUT_SECONDS = 20.0
_RECOVERY_POLL_SECONDS = 5.0


@dataclass
class ActiveSessionHandle:
    mode: Mode
    orchestrator: TradeOrchestrator
    stop_event: threading.Event
    started_at: str
    thread: threading.Thread | None = None
    last_tick: dict[str, Any] | None = None
    end_reason: str | None = None
    status: str = "running"
    consecutive_failed_ticks: int = 0
    last_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        position = self.orchestrator.position
        state = dict(self.orchestrator.session.get_state())
        state["position"] = position.to_dict() if position else None

        if self.last_tick is not None:
            balance = self.last_tick.get("balance_quote")
            if balance is not None:
                state["balance_quote"] = balance

        return {
            **self.metadata,
            "state": state,
            "active": self.status != "cancelled",
            "running": bool(self.thread and self.thread.is_alive()),
            "status": self.status,
            "started_at": self.started_at,
            "last_tick": self.last_tick,
            "end_reason": self.end_reason,
            "consecutive_failed_ticks": self.consecutive_failed_ticks,
            "last_error": self.last_error,
            "current_position": position.to_dict() if position else None,
        }


class ActiveTradingSessionManager:
    """Own live/mock sessions until their cancellation is confirmed.

    Symbols are unique across both modes. Paused, failed, and stopping sessions
    retain their slots because they may still own orders or positions.
    """

    def __init__(self, max_active_sessions: int = 2) -> None:
        if (
            isinstance(max_active_sessions, bool)
            or not isinstance(max_active_sessions, int)
            or max_active_sessions < 1
        ):
            raise ValueError("max_active_sessions must be a positive integer")

        self._max_active_sessions = max_active_sessions
        self._lock = threading.RLock()
        self._operation_lock = threading.Lock()
        self._active: dict[str, ActiveSessionHandle] = {}
        self._dashboard = TradingDashboard()

    def start(
        self,
        mode: Mode,
        symbol: str,
        orchestrator_factory: Callable[[], TradeOrchestrator],
    ) -> tuple[int, dict]:
        if mode not in {Mode.MOCK, Mode.LIVE}:
            raise ValueError("only mock and live sessions can be managed")

        symbol = symbol.strip().upper()
        if not symbol:
            raise ValueError("symbol must be a non-empty string")

        with self._operation_lock, self._lock:
            if symbol in self._active:
                return 409, {
                    "mode": mode.value,
                    "result": {
                        "message": (
                            f"there is already an active trading session "
                            f"for symbol {symbol}"
                        ),
                        "active_session": self._active[symbol].summary(),
                    },
                }

            if len(self._active) >= self._max_active_sessions:
                return 409, {
                    "mode": mode.value,
                    "result": {
                        "message": (
                            "maximum active trading sessions reached; "
                            "cancel a session before starting another"
                        ),
                        "max_active_sessions": self._max_active_sessions,
                        "active_sessions": [
                            handle.summary() for handle in self._active.values()
                        ],
                    },
                }

            orchestrator = orchestrator_factory()

            metadata = orchestrator.session_metadata()
            metadata["requested_mode"] = mode.value
            metadata["exchange_req_max_retries"] = (
                orchestrator.config.exchange_req_max_retries
            )

            is_suspended = bool(metadata["state"].get("trading_suspended", False))
            handle = ActiveSessionHandle(
                mode=mode,
                orchestrator=orchestrator,
                stop_event=threading.Event(),
                started_at=utc_now_iso(),
                status="paused" if is_suspended else "running",
                last_error=(
                    metadata["state"].get("suspension_reason") if is_suspended else None
                ),
                metadata=metadata,
            )
            handle.thread = threading.Thread(
                target=self._run_session,
                args=(handle,),
                name=f"trading-session-{mode.value}-{metadata['session_id']}",
                daemon=True,
            )

            orchestrator.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "session_started",
                    "mode": mode.value,
                    "session_id": metadata["session_id"],
                    "symbol": metadata["symbol"],
                    "interval": metadata["interval"],
                    "market_type": metadata["market_type"],
                    "status": handle.status,
                }
            )

            self._active[symbol] = handle
            self._show_dashboard(handle)

            try:
                handle.thread.start()
            except Exception:
                # Initialization may have observed an existing live position.
                # Keep the reservation so explicit cancellation can reconcile it.
                handle.status = "failed"
                handle.end_reason = "thread_start_failed"
                handle.last_error = "Could not start trading thread"
                self._show_dashboard(handle)
                raise

            return 200, {
                "mode": mode.value,
                "result": {
                    "message": "trading session started",
                    "session": handle.summary(),
                },
            }

    def cancel(self, symbol: str | None = None) -> tuple[int, dict]:
        """Request shutdown for one symbol or, if omitted, all managed sessions.

        Wait for workers before closing positions. Sessions still running or
        failing cleanup retain their slots and appear in remaining_sessions.
        """
        if symbol is not None:
            symbol = symbol.strip().upper()
            if not symbol:
                raise ValueError("symbol must be a non-empty string")

        with self._operation_lock:
            with self._lock:
                handles = [
                    handle
                    for active_symbol, handle in self._active.items()
                    if symbol is None or active_symbol == symbol
                ]

                if not handles:
                    message = (
                        "there is no active trading session"
                        if symbol is None
                        else f"there is no active trading session for symbol {symbol}"
                    )
                    return 200, {
                        "mode": "cancel",
                        "result": {
                            "message": message,
                            "symbol": symbol,
                            "cancelled_sessions": [],
                            "remaining_sessions": [],
                        },
                    }

                for handle in handles:
                    handle.status = "stopping"
                    handle.stop_event.set()
                    handle.orchestrator.request_stop()

            for handle in handles:
                self._show_dashboard(handle)

            # Give all loops a shared join deadline rather than waiting the full
            # timeout separately for every session.
            join_deadline = time.monotonic() + _THREAD_JOIN_TIMEOUT_SECONDS
            for handle in handles:
                if handle.thread is not None and handle.thread.is_alive():
                    handle.thread.join(
                        timeout=max(join_deadline - time.monotonic(), 0.0)
                    )

            cancelled_sessions = []
            remaining_sessions = []

            for handle in handles:
                if handle.thread is not None and handle.thread.is_alive():
                    handle.last_error = (
                        "An exchange operation is still in progress. Retry cancel."
                    )
                    self._show_dashboard(handle)
                    remaining_sessions.append(handle.summary())
                    continue

                try:
                    cancel_result = handle.orchestrator.cancel_active_trades(
                        reason="session_cancelled"
                    )
                    handle.orchestrator.session.append_event(
                        {
                            "ts": utc_now_iso(),
                            "type": "session_cancel_completed",
                            "session_id": handle.metadata["session_id"],
                        }
                    )
                except Exception as exc:
                    # One failed cancellation must not skip the other sessions.
                    handle.last_error = str(exc)
                    self._show_dashboard(handle)
                    remaining_sessions.append(handle.summary())

                    logger.exception(
                        "Session cancellation incomplete session_id=%s",
                        handle.metadata["session_id"],
                    )
                    continue

                handle.status = "cancelled"
                handle.end_reason = "cancelled"
                handle.last_error = None

                with self._lock:
                    active_symbol = handle.orchestrator.symbol.strip().upper()
                    if self._active.get(active_symbol) is handle:
                        del self._active[active_symbol]
                    self._dashboard.remove(handle.metadata["session_id"])

                cancelled_sessions.append(
                    {
                        "session": handle.summary(),
                        "cancel_result": cancel_result,
                    }
                )

            incomplete = bool(remaining_sessions)
            return (503 if incomplete else 200), {
                "mode": "cancel",
                "result": {
                    "message": (
                        "some trading sessions could not be fully cancelled; "
                        "they remain reserved. Retry cancel."
                        if incomplete
                        else "trading sessions cancelled"
                    ),
                    "symbol": symbol,
                    "cancelled_sessions": cancelled_sessions,
                    "remaining_sessions": remaining_sessions,
                },
            }

    def _run_session(self, handle: ActiveSessionHandle) -> None:
        logger.info(
            "Trading session started: %s %s %s",
            handle.mode.value,
            handle.orchestrator.symbol,
            handle.orchestrator.interval,
        )

        try:
            while not handle.stop_event.is_set():
                next_tick_at = time.monotonic() + (
                    seconds_until_next_interval_boundary(handle.orchestrator.interval)
                    + SESSION_TICK_GRACE_SECONDS
                )

                self._poll_once(handle)

                wait_seconds = (
                    _RECOVERY_POLL_SECONDS
                    if handle.status in {"paused", "retrying"}
                    else max(next_tick_at - time.monotonic(), 0.0)
                )

                if handle.stop_event.wait(timeout=wait_seconds):
                    break

            if handle.status != "failed":
                handle.status = "stopping"
                handle.end_reason = "stopped"

        except Exception as exc:
            handle.status = "failed"
            handle.end_reason = "failed"
            handle.last_error = str(exc)

            logger.exception(
                "Trading session stopped after failure session_id=%s",
                handle.metadata["session_id"],
            )

        finally:
            # Failure cleanup must never cancel orders or close positions.
            try:
                handle.orchestrator.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "session_loop_stopped",
                        "session_id": handle.metadata["session_id"],
                        "reason": handle.end_reason,
                        "last_error": handle.last_error,
                        "consecutive_failed_ticks": handle.consecutive_failed_ticks,
                    }
                )
            except Exception:
                logger.exception("Failed to persist session stop event")

            self._show_dashboard(handle)

            logger.info(
                "Trading loop stopped: reason=%s. "
                "No failure-triggered position closure was requested. "
                "Session remains reserved.",
                handle.end_reason,
            )

    def _poll_once(self, handle: ActiveSessionHandle) -> None:
        try:
            tick = (
                handle.orchestrator.observe_only()
                if handle.status == "paused"
                else handle.orchestrator.poll_once()
            )

        except OrderSubmissionUncertain as exc:
            handle.orchestrator.suspend_trading(
                str(exc),
                order_id=getattr(exc, "order_id", None),
            )
            handle.last_error = str(exc)

            if not handle.stop_event.is_set():
                handle.status = "paused"

            handle.orchestrator.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "session_trading_paused",
                    "session_id": handle.metadata["session_id"],
                    "reason": "execution_uncertain",
                    "error": str(exc),
                    "order_id": getattr(exc, "order_id", None),
                }
            )

            logger.error(
                "Trading paused; monitoring continues without new orders "
                "session_id=%s error=%s",
                handle.metadata["session_id"],
                exc,
            )
            self._show_dashboard(handle)
            return

        except RecoverableExchangeError as exc:
            if handle.stop_event.is_set():
                return

            handle.consecutive_failed_ticks += 1
            handle.last_error = str(exc)

            if handle.status != "paused":
                handle.status = "retrying"

            logger.warning(
                "Exchange operation failed; retrying in %.1fs "
                "session_id=%s consecutive_failures=%s error=%s",
                _RECOVERY_POLL_SECONDS,
                handle.metadata["session_id"],
                handle.consecutive_failed_ticks,
                exc,
            )
            self._show_dashboard(handle)
            return

        if handle.consecutive_failed_ticks:
            logger.info(
                "Exchange connection recovered session_id=%s failed_polls=%s",
                handle.metadata["session_id"],
                handle.consecutive_failed_ticks,
            )

        handle.consecutive_failed_ticks = 0
        handle.last_tick = tick

        if not handle.stop_event.is_set():
            if handle.status == "paused" or tick["status"] == "paused":
                handle.status = "paused"
                if handle.last_error is None:
                    handle.last_error = handle.orchestrator.session.get_state().get(
                        "suspension_reason"
                    )
            else:
                handle.status = "running"
                handle.last_error = None

        self._show_dashboard(handle)

    def _show_dashboard(self, handle: ActiveSessionHandle) -> None:
        try:
            orchestrator = handle.orchestrator
            position = orchestrator.position
            snapshot = {
                "session": handle.summary(),
                "tick": handle.last_tick or {},
                "position": position.to_dict() if position else None,
                "quote_asset": orchestrator.rules.quote_asset,
                "stop_loss_pct": getattr(orchestrator.strategy, "stop_loss_pct", None),
                "take_profit_pct": getattr(
                    orchestrator.strategy, "take_profit_pct", None
                ),
            }

            with self._lock:
                symbol = orchestrator.symbol.strip().upper()
                if self._active.get(symbol) is handle:
                    self._dashboard.update(snapshot)

        except Exception:
            logger.warning("Could not update HTML dashboard", exc_info=True)

    def render_dashboard_html(self, *, bg: str | None = None) -> str:
        """Render cached snapshots without exchange/storage I/O."""
        return self._dashboard.render_html(bg=bg)
