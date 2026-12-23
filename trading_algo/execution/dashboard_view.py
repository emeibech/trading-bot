from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..utils import SESSION_TICK_GRACE_SECONDS, interval_to_ms, now_ms


@dataclass(frozen=True)
class DashboardRow:
    label: str
    value: str
    style: str = ""
    age_seconds: int | None = None
    poll_seconds: int | None = None


@dataclass(frozen=True)
class DashboardSection:
    title: str
    rows: tuple[DashboardRow, ...]
    style: str


@dataclass(frozen=True)
class DashboardView:
    title: str
    subtitle: str
    status: str
    status_style: str
    sections: tuple[DashboardSection, ...]
    activity: tuple[tuple[str, str, str], ...]
    symbol: str = "—"
    interval: str = "—"
    observed_at: str = ""


def build_dashboard_view(
    snapshot: dict[str, Any],
    activity: list[tuple[str, str, str]],
) -> DashboardView:
    """Calculate display values from a cached snapshot without external I/O."""
    session = snapshot.get("session", {})
    tick = snapshot.get("tick", {})
    position = snapshot.get("position")
    candle = tick.get("candle") or {}
    quote_asset = snapshot.get("quote_asset", "")
    mode = session.get("mode")

    failed_ticks = session.get("consecutive_failed_ticks", 0)
    status = session.get("status", "running")
    display_status = "recovering" if status == "running" and failed_ticks else status
    status_style = {
        "running": "green",
        "recovering": "yellow",
        "stopping": "yellow",
        "cancelled": "dim",
        "failed": "red",
    }.get(display_status, "white")

    position_rows: list[DashboardRow] = []
    position_style = "cyan"

    if position is None:
        position_rows.extend(
            [
                DashboardRow("Position", "FLAT", "bold cyan"),
                DashboardRow("Unrealized PnL", f"0.0000 {quote_asset}"),
                DashboardRow(
                    "Last closed price",
                    _number(candle.get("close_price"), 4),
                ),
            ]
        )
    else:
        side = position["side"]
        position_style = "green" if side == "long" else "red"
        price = position.get("mark_price")
        pnl = position.get("unrealized_pnl")

        if mode == "live" and pnl is not None:
            pnl_source = "Binance position snapshot"
            price_label = "Binance mark price"
        else:
            price = candle.get("close_price")
            pnl_source = "Estimate at last candle close"
            price_label = "Last closed price"
            direction = 1 if side == "long" else -1
            pnl = (
                direction * (price - position["entry_price"]) * position["qty"]
                if price is not None
                else None
            )

        pnl_style = "dim" if pnl is None else "green" if pnl >= 0 else "red"
        liquidation_price = position.get("liquidation_price")
        liquidation_price = (
            liquidation_price if liquidation_price and liquidation_price > 0 else None
        )

        position_rows.extend(
            [
                DashboardRow("Position", side.upper(), f"bold {position_style}"),
                DashboardRow("Quantity", _number(position["qty"], 8)),
                DashboardRow("Entry price", _number(position["entry_price"], 4)),
                DashboardRow(price_label, _number(price, 4)),
                DashboardRow(
                    "Unrealized PnL",
                    f"{_number(pnl, 4, signed=True)} {quote_asset}",
                    f"bold {pnl_style}",
                ),
                DashboardRow("PnL source", pnl_source),
                DashboardRow(
                    "Position notional",
                    (
                        f"{_number(position['qty'] * price, 4)} {quote_asset}"
                        if price is not None
                        else "—"
                    ),
                ),
                DashboardRow(
                    "Liquidation price",
                    _number(liquidation_price, 4),
                ),
                DashboardRow(
                    "Position metrics observed",
                    _timestamp(position.get("observed_at_ms")),
                ),
            ]
        )

    signal = tick.get("signal") or "—"
    signal_style = {
        "buy": "green",
        "sell": "red",
        "hold": "dim",
    }.get(signal, "white")

    strategy_rows = [
        DashboardRow("Signal", signal.upper(), signal_style),
        DashboardRow("Momentum", _number(tick.get("momentum"), 6)),
    ]
    strategy_rows.extend(_volume_rows(tick))

    stop_price = None
    take_price = None

    if position is not None:
        side = position["side"]
        volume = (tick.get("diagnostics") or {}).get("volume") or {}
        reversed_direction = volume.get("reverse_active") is True

        # A reversed buy signal targets SHORT, so the momentum mapping for
        # closing/reversing an existing position is also inverted.
        exit_target_key = (
            ("buy_level" if side == "long" else "sell_level")
            if reversed_direction
            else ("sell_level" if side == "long" else "buy_level")
        )

        strategy_rows.append(
            DashboardRow(
                "Exit / reversal momentum target",
                _number(tick.get(exit_target_key), 6),
            )
        )

        direction = 1 if side == "long" else -1
        entry_price = position["entry_price"]
        stop_pct = snapshot.get("stop_loss_pct")
        take_pct = snapshot.get("take_profit_pct")

        if stop_pct is not None and stop_pct > 0:
            stop_price = entry_price * (1 - direction * stop_pct)

        if take_pct is not None and take_pct > 0:
            take_price = entry_price * (1 + direction * take_pct)

    strategy_rows.extend(
        [
            DashboardRow(
                "Configured stop price",
                _number(stop_price, 4),
                "yellow",
            ),
            DashboardRow(
                "Configured take-profit price",
                _number(take_price, 4),
                "green",
            ),
        ]
    )

    state = session.get("state", {})
    balance = tick.get("balance_quote")
    if balance is None:
        balance = state.get("balance_quote")

    balance_label = "Paper equity"
    if mode == "live" and session.get("market_type") == "spot":
        balance_label = "Portfolio equity"
        if position is not None:
            mark = position.get("mark_price") or candle.get("close_price")
            balance = (
                balance + position["qty"] * mark
                if balance is not None and mark is not None
                else None
            )
    elif mode == "live":
        balance_label = "Margin balance"
        balance = state.get("margin_balance_quote")

    age = _snapshot_age(tick.get("observed_at"))
    health_rows = [
        DashboardRow(balance_label, f"{_number(balance, 4)} {quote_asset}"),
        DashboardRow("Last tick", str(tick.get("status", "waiting"))),
        DashboardRow(
            "Snapshot observed",
            str(tick.get("observed_at") or session.get("started_at", "—")),
        ),
        DashboardRow(
            "Snapshot age", _duration(age) if age is not None else "—", age_seconds=age
        ),
        DashboardRow(
            "Candle closed (UTC)",
            _timestamp(candle.get("close_time")),
        ),
        DashboardRow(
            "Candle O / H / L / C",
            " / ".join(
                _number(candle.get(key), 4)
                for key in ("open", "high", "low", "close_price")
            ),
        ),
        DashboardRow("Candle volume", _number(candle.get("volume"), 4)),
        DashboardRow(
            "Failed ticks",
            str(failed_ticks),
            "yellow" if failed_ticks else "green",
        ),
        DashboardRow(
            "Request retries",
            str(session.get("exchange_req_max_retries", 5)),
        ),
    ]

    if status == "running":
        interval = interval_to_ms(session["interval"]) // 1000
        elapsed = (now_ms() // 1000 - SESSION_TICK_GRACE_SECONDS) % interval
        wait_seconds = interval - elapsed
        health_rows.append(
            DashboardRow(
                "Next scheduled candle poll",
                _duration(wait_seconds),
                "cyan",
                poll_seconds=wait_seconds,
            )
        )

    if session.get("last_error"):
        health_rows.append(
            DashboardRow("Last error", str(session["last_error"]), "red")
        )

    return DashboardView(
        title=(
            f"{session.get('symbol', '—')} · "
            f"{str(mode or '—').upper()} · "
            f"{session.get('interval', '—')} · "
            f"configured leverage {session.get('leverage', '—')}x"
        ),
        subtitle=(
            f"Strategy: {session.get('strategy_name', '—')} | "
            f"Market: {session.get('market_type', '—')}"
        ),
        status=display_status.upper(),
        status_style=status_style,
        sections=(
            DashboardSection("Position", tuple(position_rows), position_style),
            DashboardSection("Strategy targets", tuple(strategy_rows), "magenta"),
            DashboardSection(
                "Market / session health",
                tuple(health_rows),
                "blue",
            ),
        ),
        activity=tuple(activity),
        symbol=str(session.get("symbol", "—")),
        interval=str(session.get("interval", "—")),
        observed_at=str(tick.get("observed_at") or ""),
    )


def _volume_rows(tick: dict[str, Any]) -> list[DashboardRow]:
    volume = (tick.get("diagnostics") or {}).get("volume")
    if not volume:
        return []

    mode = volume.get("mode")
    ready = volume.get("ready") is True

    state_labels = {
        "disabled": ("Disabled", "dim"),
        "warming_up": ("History unavailable · entries blocked", "yellow"),
        "normal": ("Normal direction", "green"),
        "filtered": ("Filter active · entries blocked", "yellow"),
        "reversed": ("Reverse active · direction inverted", "magenta"),
    }
    state_label, state_style = state_labels.get(
        volume.get("state"),
        ("Unavailable", "dim"),
    )

    threshold_display = (
        "Not applied"
        if mode == "off"
        else _number(volume.get("threshold"), 6)
        if ready
        else "Unavailable"
    )

    return [
        DashboardRow(
            "Volume history window",
            f"{volume.get('window_days', '—')} days",
        ),
        DashboardRow(
            "Volume multiplier",
            f"{_number(volume.get('multiplier'), 3)}×",
        ),
        DashboardRow(
            "Volume state",
            state_label,
            state_style,
        ),
        DashboardRow(
            "Volume threshold",
            threshold_display,
        ),
    ]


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

    return format(number, f"{'+' if signed else ''},.{decimals}f")


def _timestamp(timestamp_ms: int | None) -> str:
    if timestamp_ms is None:
        return "—"

    return datetime.fromtimestamp(
        timestamp_ms / 1000,
        tz=UTC,
    ).strftime("%Y-%m-%d %H:%M:%S UTC")


def _snapshot_age(observed_at: str | None) -> int | None:
    if not observed_at:
        return None

    timestamp = datetime.fromisoformat(observed_at)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=UTC)

    return max(
        int((datetime.now(UTC) - timestamp).total_seconds()),
        0,
    )


def _duration(total_seconds: int) -> str:
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}m {seconds:02d}s"
