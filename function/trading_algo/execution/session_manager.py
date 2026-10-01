from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..exchange.errors import RecoverableExchangeError
from ..models import Mode
from ..utils import seconds_until_next_interval_boundary, utc_now_iso
from .orchestrator import TradeOrchestrator

logger = logging.getLogger(__name__)

_SESSION_TICK_GRACE_SECONDS = 2.0
_THREAD_JOIN_TIMEOUT_SECONDS = 20.0

# Initial failed candle, first subsequent candle, second subsequent candle.
_MAX_CONSECUTIVE_FAILED_TICKS = 3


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

        return {
            **self.metadata,
            # A failed session still reserves the trading slot until cleanup.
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
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_lock = threading.Lock()
        self._active: ActiveSessionHandle | None = None

    def start(
        self,
        mode: Mode,
        orchestrator_factory: Callable[[], TradeOrchestrator],
    ) -> tuple[int, dict]:
        with self._lock:
            if self._active is not None:
                return 409, {
                    "mode": mode.value,
                    "result": {
                        "message": (
                            "there is currently an active trading session; "
                            "cancel it before starting another"
                        ),
                        "active_session": self._active.summary(),
                    },
                }

            orchestrator = orchestrator_factory()
            metadata = orchestrator.session_metadata()
            metadata["requested_mode"] = mode.value
            metadata["exchange_req_max_retries"] = (
                orchestrator.config.exchange_req_max_retries
            )

            handle = ActiveSessionHandle(
                mode=mode,
                orchestrator=orchestrator,
                stop_event=threading.Event(),
                started_at=utc_now_iso(),
                metadata=metadata,
            )
            handle.thread = threading.Thread(
                target=self._run_session,
                args=(handle,),
                name=(f"trading-session-{mode.value}-{metadata['session_id']}"),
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
                }
            )

            self._active = handle

            try:
                handle.thread.start()
            except Exception:
                self._active = None
                raise

            return 200, {
                "mode": mode.value,
                "result": {
                    "message": "trading session started",
                    "session": handle.summary(),
                },
            }

    def cancel(self) -> tuple[int, dict]:
        # Serialize cleanup requests without holding the manager lock while
        # waiting for the worker or making exchange calls.
        with self._cancel_lock:
            with self._lock:
                handle = self._active

                if handle is None:
                    return 200, {
                        "mode": "cancel",
                        "result": {
                            "message": "there is no active trading session",
                            "active_session": None,
                        },
                    }

                handle.status = "stopping"
                handle.stop_event.set()
                handle.orchestrator.request_stop()

            if handle.thread is not None:
                handle.thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)

                if handle.thread.is_alive():
                    return 503, {
                        "mode": "cancel",
                        "result": {
                            "message": (
                                "session is stopping; an exchange operation "
                                "is still in progress. Retry cancel."
                            ),
                            "active_session": handle.summary(),
                        },
                    }

            try:
                cancel_result = handle.orchestrator.cancel_active_trades(
                    reason="session_cancelled"
                )
            except RecoverableExchangeError as exc:
                handle.last_error = str(exc)

                logger.warning(
                    "Session cancellation incomplete session_id=%s error=%s",
                    handle.metadata["session_id"],
                    exc,
                )
                return 503, {
                    "mode": "cancel",
                    "result": {
                        "message": (
                            "could not confirm that orders and positions "
                            "are closed; session remains reserved. Retry cancel."
                        ),
                        "active_session": handle.summary(),
                    },
                }
            except Exception as exc:
                handle.last_error = str(exc)
                raise

            handle.status = "cancelled"
            handle.end_reason = "cancelled"
            handle.last_error = None

            handle.orchestrator.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "session_cancel_completed",
                    "session_id": handle.metadata["session_id"],
                }
            )

            with self._lock:
                if self._active is handle:
                    self._active = None

            return 200, {
                "mode": "cancel",
                "result": {
                    "message": "trading session cancelled",
                    "cancel_result": cancel_result,
                    "active_session": None,
                    "ended_session": handle.summary(),
                },
            }

    def shutdown(self) -> None:
        try:
            status, payload = self.cancel()

            if status != 200:
                logger.error(
                    "Shutdown cleanup incomplete: %s",
                    json.dumps(payload, default=str),
                )
        except Exception:
            logger.exception("Failed to cancel active session during shutdown")

    def _run_session(self, handle: ActiveSessionHandle) -> None:
        logger.info(
            "\ntrading_session_started %s\n",
            json.dumps(handle.summary(), default=str, sort_keys=True),
        )

        try:
            if not handle.stop_event.is_set():
                self._poll_once(handle)

            while not handle.stop_event.is_set():
                wait_seconds = (
                    seconds_until_next_interval_boundary(handle.orchestrator.interval)
                    + _SESSION_TICK_GRACE_SECONDS
                )

                if handle.stop_event.wait(timeout=wait_seconds):
                    break

                self._poll_once(handle)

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
            try:
                handle.orchestrator.session.append_event(
                    {
                        "ts": utc_now_iso(),
                        "type": "session_loop_stopped",
                        "session_id": handle.metadata["session_id"],
                        "reason": handle.end_reason,
                        "last_error": handle.last_error,
                        "consecutive_failed_ticks": (handle.consecutive_failed_ticks),
                    }
                )
            except Exception:
                logger.exception("Failed to persist session stop event")

            logger.info(
                "trading_session_stopped %s",
                json.dumps(handle.summary(), default=str, sort_keys=True),
            )

            # Do not release the slot here. A stopped worker may still have
            # exchange exposure. Only successful cancel releases the session.

    def _poll_once(self, handle: ActiveSessionHandle) -> None:
        try:
            tick = handle.orchestrator.poll_once()
        except RecoverableExchangeError as exc:
            if handle.stop_event.is_set():
                return

            handle.consecutive_failed_ticks += 1
            handle.last_error = str(exc)

            logger.warning(
                "trading_session_tick_failed session_id=%s "
                "failed_ticks=%s/%s interval=%s error=%s",
                handle.metadata["session_id"],
                handle.consecutive_failed_ticks,
                _MAX_CONSECUTIVE_FAILED_TICKS,
                handle.orchestrator.interval,
                exc,
            )

            if handle.consecutive_failed_ticks >= _MAX_CONSECUTIVE_FAILED_TICKS:
                raise RuntimeError(
                    "Recoverable exchange error persisted through "
                    "the second subsequent candle"
                ) from exc

            return

        if handle.consecutive_failed_ticks:
            logger.info(
                "trading_session_recovered session_id=%s previous_failed_ticks=%s",
                handle.metadata["session_id"],
                handle.consecutive_failed_ticks,
            )

        handle.consecutive_failed_ticks = 0
        handle.last_error = None
        handle.last_tick = tick

        self._log_tick(handle, tick)

    @staticmethod
    def _log_tick(
        handle: ActiveSessionHandle,
        tick: dict[str, Any],
    ) -> None:
        payload = {
            "session_id": handle.metadata["session_id"],
            "mode": handle.mode.value,
            **tick,
        }
        logger.info(
            "trading_session_tick %s\n",
            json.dumps(payload, default=str, sort_keys=True),
        )
