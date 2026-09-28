from __future__ import annotations

import json
import threading
import uuid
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
            payload = {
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
            self._write(payload)

    def _read(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(self.path.read_text())

    def _write(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.path.write_text(json.dumps(payload, indent=2))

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
            payload = json.loads(self.path.read_text())
            payload["state"].update(kwargs)
            payload["updated_at"] = utc_now_iso()
            self.path.write_text(json.dumps(payload, indent=2))

    def append_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            payload = json.loads(self.path.read_text())
            payload["events"].append(event)
            payload["updated_at"] = utc_now_iso()
            self.path.write_text(json.dumps(payload, indent=2))

    def session_file(self) -> Path:
        return self.path
