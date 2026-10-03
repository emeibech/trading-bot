from __future__ import annotations

import json
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ..models import MarketType, Mode
from ..utils import utc_now_iso


class SessionStore:
    def __init__(
        self,
        project_dir: Path,
        mode: Mode,
        market_type: MarketType,
        symbol: str,
        interval: str,
        strategy_name: str,
        session_id: str | None = None,
    ) -> None:
        self.project_dir = project_dir
        self.dir = self.project_dir / "tmp"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self.session_id = session_id or str(uuid.uuid4())
        self.path = self.dir / f"{self.session_id}.json"

        if not self.path.exists():
            self._write(
                {
                    "session_id": self.session_id,
                    "created_at": utc_now_iso(),
                    "mode": mode.value,
                    "market_type": market_type.value,
                    "symbol": symbol,
                    "interval": interval,
                    "strategy_name": strategy_name,
                    "state": {
                        "last_processed_open_time": None,
                        "balance_quote": None,
                        "position": None,
                    },
                    "events": [],
                }
            )

    @staticmethod
    def _json_default(value: Any) -> str:
        # Dates are persisted as ISO 8601 strings; datetime offsets are preserved.
        if isinstance(value, (datetime, date)):
            return value.isoformat()

        raise TypeError(
            f"Object of type {type(value).__name__} is not JSON serializable"
        )

    def _read(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, payload: dict[str, Any]) -> None:
        with self._lock:
            serialized = json.dumps(
                payload,
                indent=2,
                default=self._json_default,
            )
            self.path.write_text(serialized, encoding="utf-8")

    def get_state(self) -> dict[str, Any]:
        return self._read()["state"]

    def describe(self) -> dict[str, Any]:
        payload = self._read()
        return {
            "session_id": payload["session_id"],
            "session": str(self.path),
            "created_at": payload.get("created_at"),
            "updated_at": payload.get("updated_at"),
            "mode": payload["mode"],
            "market_type": payload["market_type"],
            "symbol": payload["symbol"],
            "interval": payload["interval"],
            "strategy_name": payload["strategy_name"],
            "state": payload["state"],
        }

    def update_state(self, **kwargs: Any) -> None:
        with self._lock:
            payload = self._read()
            payload["state"].update(kwargs)
            payload["updated_at"] = utc_now_iso()
            self._write(payload)

    def append_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            payload = self._read()
            payload["events"].append(event)
            payload["updated_at"] = utc_now_iso()
            self._write(payload)

    def session_file(self) -> Path:
        return self.path
