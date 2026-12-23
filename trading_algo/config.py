from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AppConfig:
    """Service settings loaded at startup. Uvicorn loads .env before from_env runs."""

    project_dir: Path
    binance_api_key: str = field(default="", repr=False)
    binance_api_secret: str = field(default="", repr=False)
    mock_initial_balance: float = 100.0
    fee_bps: float = 2.0
    request_timeout_seconds: int = 30
    testnet: bool = False
    # Accepted for compatibility; live execution uses its own fixed order policy.
    live_prefer_limit_orders: bool = True
    live_limit_order_timeout_seconds: float = 10.0
    live_order_status_poll_seconds: float = 0.5
    exchange_req_max_retries: int = 5
    max_active_trading_sessions: int = 2

    def __post_init__(self) -> None:
        maximum = self.max_active_trading_sessions
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
            raise ValueError("max_active_trading_sessions must be a positive integer")

    @classmethod
    def from_env(cls, project_dir: str | Path | None = None) -> AppConfig:
        return cls.from_mapping(os.environ, project_dir=project_dir)

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, object],
        project_dir: str | Path | None = None,
    ) -> AppConfig:
        """Resolve missing or None values from the environment, then defaults."""
        return cls.from_values(
            project_dir=project_dir,
            binance_api_key=mapping.get("BINANCE_API_KEY"),
            binance_api_secret=mapping.get("BINANCE_API_SECRET"),
            mock_initial_balance=mapping.get("MOCK_INITIAL_BALANCE"),
            fee_bps=mapping.get("FEE_BPS"),
            request_timeout_seconds=mapping.get("REQUEST_TIMEOUT_SECONDS"),
            testnet=mapping.get("BINANCE_TESTNET"),
            live_prefer_limit_orders=mapping.get("LIVE_PREFER_LIMIT_ORDERS"),
            live_limit_order_timeout_seconds=mapping.get(
                "LIVE_LIMIT_ORDER_TIMEOUT_SECONDS"
            ),
            live_order_status_poll_seconds=mapping.get(
                "LIVE_ORDER_STATUS_POLL_SECONDS"
            ),
            max_active_trading_sessions=mapping.get("MAX_ACTIVE_TRADING_SESSIONS"),
        )

    @classmethod
    def from_values(
        cls,
        project_dir: str | Path | None = None,
        *,
        binance_api_key: str | None = None,
        binance_api_secret: str | None = None,
        mock_initial_balance: float | str | None = None,
        fee_bps: float | str | None = None,
        request_timeout_seconds: int | str | None = None,
        testnet: bool | str | None = None,
        live_prefer_limit_orders: bool | str | None = None,
        live_limit_order_timeout_seconds: float | str | None = None,
        live_order_status_poll_seconds: float | str | None = None,
        max_active_trading_sessions: int | str | None = None,
    ) -> AppConfig:
        maximum = cls._value_or_env(
            max_active_trading_sessions,
            "MAX_ACTIVE_TRADING_SESSIONS",
            "2",
        )
        if isinstance(maximum, str):
            try:
                maximum = int(maximum)
            except ValueError as exc:
                raise ValueError(
                    "max_active_trading_sessions must be a positive integer"
                ) from exc

        return cls(
            project_dir=cls._resolve_project_dir(project_dir),
            binance_api_key=cls._value_or_env(binance_api_key, "BINANCE_API_KEY", ""),
            binance_api_secret=cls._value_or_env(
                binance_api_secret, "BINANCE_API_SECRET", ""
            ),
            mock_initial_balance=float(
                cls._value_or_env(mock_initial_balance, "MOCK_INITIAL_BALANCE", "100")
            ),
            fee_bps=float(cls._value_or_env(fee_bps, "FEE_BPS", "2")),
            request_timeout_seconds=int(
                cls._value_or_env(
                    request_timeout_seconds, "REQUEST_TIMEOUT_SECONDS", "30"
                )
            ),
            testnet=cls._parse_bool(
                cls._value_or_env(testnet, "BINANCE_TESTNET", "false")
            ),
            live_prefer_limit_orders=cls._parse_bool(
                cls._value_or_env(
                    live_prefer_limit_orders, "LIVE_PREFER_LIMIT_ORDERS", "true"
                )
            ),
            live_limit_order_timeout_seconds=float(
                cls._value_or_env(
                    live_limit_order_timeout_seconds,
                    "LIVE_LIMIT_ORDER_TIMEOUT_SECONDS",
                    "10",
                )
            ),
            live_order_status_poll_seconds=float(
                cls._value_or_env(
                    live_order_status_poll_seconds,
                    "LIVE_ORDER_STATUS_POLL_SECONDS",
                    "0.5",
                )
            ),
            max_active_trading_sessions=maximum,
        )

    @staticmethod
    def _resolve_project_dir(project_dir: str | Path | None) -> Path:
        return Path(project_dir or os.getcwd()).resolve()

    @staticmethod
    def _value_or_env(value: object | None, env_name: str, default: str) -> object:
        return value if value is not None else os.getenv(env_name, default)

    @staticmethod
    def _parse_bool(value: bool | str) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
