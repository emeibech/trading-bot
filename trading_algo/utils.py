from __future__ import annotations

import time
from datetime import UTC, date, datetime
from datetime import time as dt_time
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

SESSION_TICK_GRACE_SECONDS = 2


def now_ms() -> int:
    return int(time.time() * 1000)


def utc_now_iso() -> str:
    return pd.Timestamp.now(UTC).isoformat()


def normalize_interval(interval: str) -> str:
    return interval.strip().lower().replace(" ", "")


def interval_to_ms(interval: str) -> int:
    iv = normalize_interval(interval)
    unit = iv[-1]
    n = int(iv[:-1])

    if unit == "m":
        return n * 60_000
    if unit == "h":
        return n * 3_600_000
    if unit == "d":
        return n * 86_400_000
    if unit == "w":
        return n * 7 * 86_400_000
    raise ValueError(f"Unsupported interval: {interval}")


def seconds_until_next_interval_boundary(
    interval: str, current_time_ms: int | None = None
) -> float:
    current_ms = now_ms() if current_time_ms is None else int(current_time_ms)
    step_ms = interval_to_ms(interval)
    next_boundary_ms = ((current_ms // step_ms) + 1) * step_ms
    return max((next_boundary_ms - current_ms) / 1000.0, 0.0)


def floor_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    d_value = Decimal(str(value))
    d_step = Decimal(str(step))
    floored = (d_value // d_step) * d_step
    return float(floored)


def safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
        return float(v)
    except Exception:  # noqa: BLE001
        return None


def true_range(
    high: pd.Series, low: pd.Series, close: pd.Series, handle_na: bool = True
) -> pd.Series:
    prev_close = close.shift(1)
    hl = high - low
    hc = (high - prev_close).abs()
    lc = (low - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    if handle_na:
        tr = tr.where(prev_close.notna(), hl)
    return tr


def rolling_linreg_last(series: pd.Series, length: int, offset: int = 0) -> pd.Series:
    x = np.arange(length, dtype=float)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def _calc(window: np.ndarray) -> float:
        if np.isnan(window).any():
            return np.nan
        y = window.astype(float)
        y_mean = y.mean()
        slope = ((x - x_mean) * (y - y_mean)).sum() / denom
        intercept = y_mean - slope * x_mean
        return intercept + slope * (length - 1 - offset)

    return series.rolling(length).apply(_calc, raw=True)


def parse_date_input_to_ms(
    value: str | date | datetime | float | None, *, end_of_day: bool = False
) -> int | None:
    """
    Normalizes common human inputs into UTC epoch milliseconds.

    Supported:
    - 'YYYY-MM-DD'
    - datetime.date
    - datetime.datetime
    - int/float epoch seconds
    - int/float epoch milliseconds

    Semantics:
    - start_date='2026-07-31' -> 2026-07-31T00:00:00.000Z
    - end_date='2026-07-31'   -> 2026-07-31T23:59:59.999Z
    """
    if value is None:
        return None

    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=UTC)
        return int(dt.timestamp() * 1000)

    if isinstance(value, date):
        base = datetime.combine(
            value,
            dt_time.max if end_of_day else dt_time.min,
            tzinfo=UTC,
        )
        if end_of_day:
            base = base.replace(microsecond=999000)
        return int(base.timestamp() * 1000)

    if isinstance(value, str):
        value = value.strip()
        try:
            d = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid date format: {value}. Expected YYYY-MM-DD."
            ) from exc
        return parse_date_input_to_ms(d, end_of_day=end_of_day)

    if isinstance(value, (int, float)):
        ivalue = int(value)
        if ivalue < 10_000_000_000:
            return ivalue * 1000
        return ivalue

    raise TypeError(f"Unsupported date input type: {type(value).__name__}")


def wilder_rsi(source: pd.Series, length: int) -> pd.Series:
    """
    Calculate RSI using SMA-seeded Wilder smoothing.

    The first value requires `length` price changes, hence `length + 1` prices.
    Missing prices reset initialization.

    Boundary convention: zero average loss returns 100, including a completely
    flat initialized window; otherwise zero average gain returns 0.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError("RSI length must be a positive integer")

    change = source.astype(float).diff()
    gain = change.clip(lower=0)
    loss = (-change).clip(lower=0)

    gain_values = gain.to_numpy(dtype=float)
    loss_values = loss.to_numpy(dtype=float)
    gain_seeds = gain.rolling(length).mean().to_numpy(dtype=float)
    loss_seeds = loss.rolling(length).mean().to_numpy(dtype=float)

    values = np.full(len(source), np.nan)
    average_gain = np.nan
    average_loss = np.nan
    alpha = 1.0 / length

    for i, (current_gain, current_loss) in enumerate(
        zip(gain_values, loss_values, strict=True)
    ):
        if np.isnan(current_gain) or np.isnan(current_loss):
            average_gain = np.nan
            average_loss = np.nan
            continue

        if np.isnan(average_gain) or np.isnan(average_loss):
            average_gain = gain_seeds[i]
            average_loss = loss_seeds[i]
        else:
            average_gain = alpha * current_gain + (1.0 - alpha) * average_gain
            average_loss = alpha * current_loss + (1.0 - alpha) * average_loss

        if np.isnan(average_gain) or np.isnan(average_loss):
            continue

        if average_loss == 0:
            values[i] = 100.0
        elif average_gain == 0:
            values[i] = 0.0
        else:
            values[i] = 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    return pd.Series(values, index=source.index, name="rsi")
