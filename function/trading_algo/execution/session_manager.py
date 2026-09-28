from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..models import Mode
from ..utils import seconds_until_next_interval_boundary, utc_now_iso
from .orchestrator import TradeOrchestrator

logger = logging.getLogger(__name__)

_SESSION_TICK_GRACE_SECONDS = 2.0
_THREAD_JOIN_TIMEOUT_SECONDS = 20.0


@dataclass
class ActiveSessionHandle:
    mode: Mode
    orchestrator: TradeOrchestrator
    stop_event: threading.Event
    started_at: str
    thread: threading.Thread | None = None
    last_tick: dict[str, Any] | None = None
    end_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        session = dict(self.metadata)
        session.update(
            {
                "active": bool(self.thread and self.thread.is_alive()),
                "started_at": self.started_at,
                "last_tick": self.last_tick,
                "end_reason": self.end_reason,
            }
        )
        return session


class ActiveTradingSessionManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: ActiveSessionHandle | None = None

    def start(
        self,
        mode: Mode,
        orchestrator_factory: Callable[[], TradeOrchestrator],
    ) -> tuple[int, dict]:
        with self._lock:
            active = self._active_locked()
            if active is not None:
                return 409, {
                    "mode": mode.value,
                    "result": {
                        "message": "there is currently an active trading session",
                        "active_session": active.summary(),
                    },
                }

            orchestrator = orchestrator_factory()
            metadata = orchestrator.session_metadata()
            metadata["requested_mode"] = mode.value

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
                }
            )

            self._active = handle
            handle.thread.start()

            return 200, {
                "mode": mode.value,
                "result": {
                    "message": "trading session started",
                    "session": handle.summary(),
                },
            }

    def cancel(self) -> tuple[int, dict]:
        with self._lock:
            handle = self._active_locked()
            if handle is None:
                return 200, {
                    "mode": "cancel",
                    "result": {
                        "message": "there is no active trading session",
                        "active_session": None,
                    },
                }
            handle.stop_event.set()
            handle.orchestrator.request_stop()

        if handle.thread is not None:
            handle.thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)

        cancel_result = handle.orchestrator.cancel_active_trades(
            reason="session_cancelled"
        )
        handle.end_reason = "cancelled"

        with self._lock:
            if self._active is handle and (
                handle.thread is None or not handle.thread.is_alive()
            ):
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
            self.cancel()
        except Exception:
            logger.exception("Failed to cancel active session during shutdown")

    def _active_locked(self) -> ActiveSessionHandle | None:
        if self._active is None:
            return None
        if self._active.thread is not None and self._active.thread.is_alive():
            return self._active
        self._active = None
        return None

    def _run_session(self, handle: ActiveSessionHandle) -> None:
        logger.info(
            "\ntrading_session_started %s\n",
            json.dumps(handle.summary(), default=str, sort_keys=True),
        )

        try:
            initial_tick = handle.orchestrator.poll_once()
            handle.last_tick = initial_tick
            self._log_tick(handle, initial_tick)

            while not handle.stop_event.is_set():
                wait_seconds = (
                    seconds_until_next_interval_boundary(handle.orchestrator.interval)
                    + _SESSION_TICK_GRACE_SECONDS
                )
                if handle.stop_event.wait(timeout=wait_seconds):
                    break

                tick = handle.orchestrator.poll_once()
                handle.last_tick = tick
                self._log_tick(handle, tick)

            if handle.end_reason is None:
                handle.end_reason = "stopped"
        except Exception:
            handle.end_reason = "failed"
            logger.exception(
                "Trading session crashed session_id=%s",
                handle.metadata.get("session_id"),
            )
        finally:
            handle.orchestrator.session.append_event(
                {
                    "ts": utc_now_iso(),
                    "type": "session_stopped",
                    "session_id": handle.metadata.get("session_id"),
                    "reason": handle.end_reason,
                }
            )
            logger.info(
                "trading_session_stopped %s",
                json.dumps(handle.summary(), default=str, sort_keys=True),
            )
            with self._lock:
                if self._active is handle:
                    self._active = None

    @staticmethod
    def _log_tick(handle: ActiveSessionHandle, tick: dict[str, Any]) -> None:
        payload = {
            "session_id": handle.metadata.get("session_id"),
            "mode": handle.mode.value,
            **tick,
        }
        logger.info(
            "trading_session_tick %s\n",
            json.dumps(payload, default=str, sort_keys=True),
        )
