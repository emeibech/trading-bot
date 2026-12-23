from __future__ import annotations

import base64
import hashlib
import logging
import threading
from collections import deque
from collections.abc import Sequence
from copy import deepcopy
from datetime import UTC, datetime
from html import escape
from typing import Any

from .dashboard_view import (
    DashboardRow,
    DashboardSection,
    DashboardView,
    build_dashboard_view,
)

_REFRESH_SECONDS = 900

_TIMER_SCRIPT = """
(() => {
    const panels = [...document.querySelectorAll('.session-block')];
    const tabs = [...document.querySelectorAll('[role="tab"]')];
    const footer = document.querySelector('.page-footer');
    const started = Date.now();
    let active;
    let request;
    let refreshing = false;

    function duration(seconds) {
        return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, '0')}s`;
    }

    async function checkSnapshot(panel) {
        const controller = new AbortController();
        request = controller;
        try {
            const response = await fetch(location.href, {
                cache: 'no-store', signal: controller.signal
            });
            if (!response.ok) throw new Error(`Dashboard HTTP ${response.status}`);
            const page = new DOMParser().parseFromString(await response.text(), 'text/html');
            if (controller.signal.aborted) return;
            const current = [...page.querySelectorAll('.session-block')].find(
                item => item.dataset.symbol === panel.dataset.symbol
            );
            if (!current || current.dataset.observed !== panel.dataset.observed ||
                current.dataset.status !== panel.dataset.status) {
                refreshing = true;
                location.reload();
            }
        } catch (error) {
            if (!controller.signal.aborted) footer.textContent = 'Snapshot unavailable · retrying…';
        } finally {
            if (request === controller) request = null;
        }
    }

    function update() {
        if (refreshing) return;
        const elapsed = Math.max(0, Math.floor((Date.now() - started) / 1000));
        const age = active?.querySelector('[data-timer="age"]');
        if (age) age.textContent = duration(Number(age.dataset.seconds) + elapsed);

        const poll = active?.querySelector('[data-timer="poll"]');
        const fallback = active ? 30 : Number(footer.dataset.seconds);
        const remaining = (poll ? Number(poll.dataset.seconds) : fallback) - elapsed;
        if (poll) poll.textContent = duration(Math.max(0, remaining));
        if (remaining > 0) {
            footer.textContent = `Next refresh in ${duration(remaining)}`;
        } else if (!poll || remaining <= -10) {
            refreshing = true;
            request?.abort();
            location.reload();
        } else if (!request) {
            footer.textContent = 'Updating snapshot…';
            checkSnapshot(active);
        }
    }

    function select(index) {
        request?.abort();
        request = null;
        active = panels[index];
        tabs.forEach((tab, i) => {
            const selected = i === index;
            tab.setAttribute('aria-selected', String(selected));
            tab.tabIndex = selected ? 0 : -1;
            panels[i].hidden = !selected;
        });
        if (active && (tabs.length || location.hash)) {
            history.replaceState(null, '', '#' + encodeURIComponent(active.dataset.symbol));
        }
        update();
    }

    function selectFromHash() {
        const index = panels.findIndex(panel =>
            encodeURIComponent(panel.dataset.symbol) === location.hash.slice(1)
        );
        select(Math.max(0, index));
    }

    tabs.forEach((tab, i) => {
        panels[i].setAttribute('role', 'tabpanel');
        panels[i].setAttribute('aria-labelledby', tab.id);
        panels[i].tabIndex = 0;
        tab.addEventListener('click', () => select(i));
        tab.addEventListener('keydown', event => {
            let next;
            switch (event.key) {
                case 'ArrowLeft': next = (i + tabs.length - 1) % tabs.length; break;
                case 'ArrowRight': next = (i + 1) % tabs.length; break;
                case 'Home': next = 0; break;
                case 'End': next = tabs.length - 1; break;
                default: return;
            }
            event.preventDefault();
            tabs[next].focus();
            select(next);
        });
    });
    if (tabs.length) tabs[0].parentElement.hidden = false;
    selectFromHash();
    window.addEventListener('hashchange', selectFromHash);
    setInterval(update, 1000);
    document.addEventListener('visibilitychange', update);
})();
"""
DASHBOARD_SCRIPT_HASH = base64.b64encode(
    hashlib.sha256(_TIMER_SCRIPT.encode()).digest()
).decode("ascii")

_LIGHT_VARIABLES = """
    color-scheme: light;
    --background: #f3f6fb;
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --foreground: #182235;
    --muted: #617087;
    --separator: #e4eaf2;
    --accent: #4f46e5;
    --glow: rgba(79, 70, 229, 0.07);
    --shadow: 0 8px 32px rgba(24, 34, 53, 0.04);
    --green: #15803d;
    --red: #b91c1c;
    --yellow: #92400e;
    --cyan: #0e7490;
    --blue: #1d4ed8;
    --magenta: #7e22ce;
"""

_CSS = """
:root {
    color-scheme: dark;
    --background: #0b101b;
    --surface: #121a28;
    --surface-subtle: #162031;
    --foreground: #edf2fa;
    --muted: #9baac0;
    --separator: #263246;
    --accent: #a5b4fc;
    --glow: rgba(99, 102, 241, 0.1);
    --shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
    --green: #86efac;
    --red: #fca5a5;
    --yellow: #fcd34d;
    --cyan: #67e8f9;
    --blue: #93c5fd;
    --magenta: #d8b4fe;
}

* {
    box-sizing: border-box;
}

html {
    min-height: 100%;
    background: var(--background);
}

body {
    margin: 0;
    color: var(--foreground);
    background:
        radial-gradient(
            ellipse at 50% 0,
            var(--glow),
            transparent 65%
        );
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 0.875rem;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
}

main {
    width: 100%;
    max-width: 60rem;
    margin-inline: auto;
    padding: clamp(0.75rem, 2vw, 1.75rem);
}

header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem 1rem;
    margin-bottom: 1rem;
    margin-inline: 0.25rem;
}

.heading {
    flex: 1 1 20rem;
    min-width: 0;
}

.eyebrow {
    margin: 0 0 0.35rem;
    color: var(--accent);
    font-size: 0.575rem;
    font-weight: 750;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

h1 {
    margin: 0;
    font-size: clamp(1.475rem, calc(3.5vw - 0.125rem), 2.225rem);
    font-weight: 750;
    letter-spacing: -0.045em;
    line-height: 1.2;
    overflow-wrap: anywhere;
}

.subtitle {
    max-width: 48rem;
    margin: 0.4rem 0 0;
    color: var(--muted);
    font-size: 0.775rem;
    overflow-wrap: anywhere;
}

.status {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    max-width: 100%;
    font-size: 0.875rem;
    font-weight: 650;
}

.status::before {
    content: "";
    flex: 0 0 0.45rem;
    height: 0.45rem;
    border-radius: 50%;
    background: currentColor;
}

.status span {
    min-width: 0;
}

.layout {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 0.75rem;
}

.section,
.activity {
    min-width: 0;
    overflow: hidden;
    border: 1px solid var(--separator);
    border-radius: 0.65rem;
    background: var(--surface);
    box-shadow: var(--shadow);
}

.section h2,
.activity-heading {
    margin: 0;
    padding: 0.65rem 0.9rem;
    border-bottom: 1px solid var(--separator);
}

h2 {
    font-size: 0.775rem;
    font-weight: 650;
    letter-spacing: -0.01em;
    overflow-wrap: anywhere;
}

dl {
    margin: 0;
    padding: 0.125rem 0.9rem;
}

.metric {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
    align-items: baseline;
    gap: 0.2rem 0.75rem;
    padding-block: 0.45rem;
    border-bottom: 1px solid var(--separator);
}

.metric:last-child {
    border-bottom: 0;
}

dt {
    color: var(--muted);
    font-size: 0.7rem;
    overflow-wrap: anywhere;
}

dd {
    min-width: 0;
    margin: 0;
    font-size: 0.775rem;
    font-weight: 550;
    font-variant-numeric: tabular-nums;
    text-align: right;
    overflow-wrap: anywhere;
}

.activity {
    margin-top: 0.75rem;
}

.activity-heading {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
}

.activity-heading h2 {
    margin: 0;
}

.timezone {
    flex-shrink: 0;
    padding: 0.1rem 0.35rem;
    border: 1px solid var(--separator);
    border-radius: 0.25rem;
    background: var(--surface-subtle);
    color: var(--muted);
    font-size: 0.525rem;
    font-weight: 650;
    letter-spacing: 0.05em;
}

.activity ul {
    margin: 0;
    padding: 0.25rem 0.9rem;
    list-style: none;
}

.activity li {
    position: relative;
    display: grid;
    grid-template-columns: minmax(0, 7.5rem) minmax(0, 1fr);
    gap: 0.2rem 0.75rem;
    padding: 0.45rem 0 0.45rem 0.85rem;
    font-size: 0.725rem;
}

.activity li::before {
    content: "";
    position: absolute;
    top: 0.8rem;
    left: 0;
    width: 0.35rem;
    height: 0.35rem;
    border-radius: 50%;
    background: var(--muted);
}

.activity li::after {
    content: "";
    position: absolute;
    top: 1.25rem;
    bottom: -0.7rem;
    left: 0.125rem;
    width: 1px;
    background: var(--separator);
}

.activity li:last-child::after {
    display: none;
}

.activity time {
    color: var(--muted);
    font-size: 0.675rem;
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}

.activity span {
    min-width: 0;
    overflow-wrap: anywhere;
}

.page-footer {
    font-variant-numeric: tabular-nums;
    margin-top: 0.75rem;
    color: var(--muted);
    font-size: 0.625rem;
    text-align: center;
}

.empty {
    min-height: 60vh;
    display: grid;
    place-items: center;
    text-align: center;
}

.empty-card {
    width: 100%;
    max-width: 34rem;
    padding: clamp(1.25rem, 4vw, 2.5rem);
    border: 1px solid var(--separator);
    border-radius: 1rem;
    background: var(--surface);
    box-shadow: var(--shadow);
}

.empty-mark {
    display: grid;
    place-items: center;
    width: 2.75rem;
    height: 2.75rem;
    margin: 0 auto 0.875rem;
    border: 1px solid var(--separator);
    border-radius: 0.65rem;
    background: var(--surface-subtle);
    color: var(--accent);
}

.empty-mark svg {
    width: 1.5rem;
    height: 1.5rem;
}

.empty h1 {
    font-size: clamp(1.375rem, calc(4vw - 0.125rem), 1.875rem);
}

.empty .subtitle {
    margin-top: 0.5rem;
}

.tone-green { color: var(--green); }
.tone-red { color: var(--red); }
.tone-yellow { color: var(--yellow); }
.tone-cyan { color: var(--cyan); }
.tone-blue { color: var(--blue); }
.tone-magenta { color: var(--magenta); }
.tone-dim { color: var(--muted); }

@media (min-width: 56rem) {
    .layout {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .section:last-child:nth-child(odd) {
        grid-column: 1 / -1;
    }
}

@media (max-width: 30rem) {
    .section h2,
    .activity-heading {
        padding-inline: 0.75rem;
    }

    dl,
    .activity ul {
        padding-inline: 0.75rem;
    }

    .metric,
    .activity li {
        grid-template-columns: minmax(0, 1fr);
    }

    dd {
        text-align: left;
    }
}
"""

_CSS += f"""
html.bg-light {{
    {_LIGHT_VARIABLES}
}}

@media (prefers-color-scheme: light) {{
    html.bg-auto {{
        {_LIGHT_VARIABLES}
    }}
}}
"""


class TradingDashboard:
    """Cache ordered session snapshots without terminal output or external I/O."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._activity: dict[str, deque[tuple[str, str, str]]] = {}

    def update(self, snapshot: dict[str, Any]) -> None:
        current = deepcopy(snapshot)
        session_id = current["session"]["session_id"]

        with self._lock:
            previous = self._snapshots.get(session_id, {})
            activity = self._activity.setdefault(session_id, deque(maxlen=5))

            session = current.get("session", {})
            previous_session = previous.get("session", {})
            tick = current.get("tick", {})
            previous_tick = previous.get("tick", {})
            now = datetime.now(UTC).strftime("%H:%M:%S")

            status = session.get("status", "running")
            if status != previous_session.get("status"):
                style = "red" if status == "failed" else "cyan"
                activity.append((now, f"Session {status}", style))

            failed_ticks = session.get("consecutive_failed_ticks", 0)
            if failed_ticks != previous_session.get("consecutive_failed_ticks", 0):
                if failed_ticks:
                    activity.append(
                        (
                            now,
                            f"Exchange unavailable; failed ticks {failed_ticks}",
                            "yellow",
                        )
                    )
                else:
                    activity.append((now, "Exchange connection recovered", "green"))

            if tick.get("observed_at") and (
                tick.get("observed_at") != previous_tick.get("observed_at")
            ):
                actions = ", ".join(
                    action["kind"] for action in tick.get("actions", [])
                )
                message = f"Signal: {tick.get('signal') or '—'}"
                if actions:
                    message += f"; proposed actions: {actions}"
                activity.append((now, message, "white"))

            # Updating a dict entry preserves its original insertion order.
            self._snapshots[session_id] = current

    def remove(self, session_id: str) -> None:
        with self._lock:
            self._snapshots.pop(session_id, None)
            self._activity.pop(session_id, None)

    def render_html(self, *, bg: str | None = None) -> str:
        with self._lock:
            cached = [
                (deepcopy(snapshot), list(self._activity[session_id]))
                for session_id, snapshot in self._snapshots.items()
            ]

        views = []
        for snapshot, activity in cached:
            session = snapshot["session"]
            if not session.get("active"):
                continue

            if session.get("last_error"):
                session["last_error"] = (
                    "Session error. Details are available in the private service logs."
                )

            try:
                view = build_dashboard_view(snapshot, activity)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Could not render HTML dashboard session_id=%s",
                    session["session_id"],
                )
                view = DashboardView(
                    title=f"{session.get('symbol', '—')} · Dashboard unavailable",
                    subtitle="Session details are temporarily unavailable.",
                    status="UNAVAILABLE",
                    status_style="yellow",
                    symbol=str(session.get("symbol", "—")),
                    interval=str(session.get("interval", "—")),
                    sections=(),
                    activity=(),
                )

            views.append((session["session_id"], view))

        return render_dashboard_page(views, bg=bg)


def render_dashboard_page(
    views: Sequence[tuple[str, DashboardView]],
    *,
    bg: str | None = None,
) -> str:
    """Render session snapshots with optional client-side timers."""
    page_class = {
        "dark": "bg-dark",
        "light": "bg-light",
    }.get(bg, "bg-auto")

    if not views:
        content = (
            '<section class="empty">'
            '<div class="empty-card">'
            '<p class="eyebrow">Trading sessions</p>'
            "<h1>There is no active trading session</h1>"
            '<p class="subtitle">'
            "Session details will appear here when available."
            "</p>"
            "</div>"
            "</section>"
        )
    else:
        content = _render_tabs(views) + "".join(
            _render_session(session_id, view, index)
            for index, (session_id, view) in enumerate(views, start=1)
        )

    session_css = """
.session-block:not([hidden]) ~ .session-block:not([hidden]) {
    margin-top: 2.5rem;
    padding-top: 2rem;
    border-top: 3px solid var(--accent);
}

.session-tabs:not([hidden]) {
    display: flex;
    gap: 0.35rem;
    overflow-x: auto;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--separator);
}

.session-tabs button {
    flex: none;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.75rem 1rem;
    background: transparent;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0.5rem 0.5rem 0 0;
    color: var(--muted);
    font: inherit;
    font-weight: 650;
    cursor: pointer;
}

.session-tabs button:hover { background: var(--surface-subtle); }
.session-tabs button:focus-visible { outline: 2px solid var(--accent); outline-offset: -3px; }
.session-tabs button[aria-selected="true"] {
    border-color: var(--accent);
    color: var(--accent);
    background: var(--glow);
}

.session-id {
    margin: 0.4rem 0 0;
    color: var(--muted);
    font-size: 0.625rem;
    overflow-wrap: anywhere;
}
"""

    return f"""<!doctype html>
<html lang="en" class="{page_class}">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="robots" content="noindex, nofollow">
    <noscript><meta http-equiv="refresh" content="{_REFRESH_SECONDS}"></noscript>
    <title>Trading sessions</title>
    <style>{_CSS}{session_css}</style>
</head>
<body>
    <main>
        {content}
        <footer class="page-footer" data-seconds="{_REFRESH_SECONDS}">
            Automatically refreshes every {_REFRESH_SECONDS} seconds
        </footer>
    </main>
    <script>{_TIMER_SCRIPT}</script>
</body>
</html>
"""


def _render_tabs(views: Sequence[tuple[str, DashboardView]]) -> str:
    if len(views) < 2:
        return ""
    buttons = "".join(
        f'<button type="button" role="tab" id="tab-{index}" '
        f'aria-controls="panel-{index}" aria-label="{escape(view.symbol)} · '
        f'{escape(view.interval)} · {escape(view.status)}">'
        f'<span class="status {_tone_class(view.status_style)}" aria-hidden="true"></span>'
        f'{escape(view.symbol)} · {escape(view.interval)}</button>'
        for index, (_, view) in enumerate(views, start=1)
    )
    return (
        '<div class="session-tabs" role="tablist" aria-label="Trading sessions" hidden>'
        f"{buttons}</div>"
    )


def _render_session(
    session_id: str,
    view: DashboardView,
    index: int,
) -> str:
    sections = "".join(_render_section(section) for section in view.sections)
    activity = "".join(
        "<li>"
        f"<time>{escape(timestamp)}</time>"
        f'<span class="{_tone_class(style)}">{escape(text)}</span>'
        "</li>"
        for timestamp, text, style in view.activity
    )
    activity_id = f"activity-title-{index}"
    heading_id = f"session-title-{index}"

    activity_section = (
        f'<section class="activity" aria-labelledby="{activity_id}">'
        '<div class="activity-heading">'
        f'<h2 id="{activity_id}">Recent activity</h2>'
        '<span class="timezone">UTC</span>'
        "</div>"
        f"<ul>{activity}</ul>"
        "</section>"
        if activity
        else ""
    )

    return (
        f'<article class="session-block" id="panel-{index}" aria-labelledby="{heading_id}" '
        f'data-symbol="{escape(view.symbol)}" data-observed="{escape(view.observed_at)}" '
        f'data-status="{escape(view.status)}">'
        "<header>"
        '<div class="heading">'
        f'<p class="eyebrow">Trading session {index}</p>'
        f'<h1 id="{heading_id}">{escape(view.title)}</h1>'
        f'<p class="subtitle">{escape(view.subtitle)}</p>'
        f'<p class="session-id">Session ID: {escape(session_id)}</p>'
        "</div>"
        f'<div class="status {_tone_class(view.status_style)}">'
        f"<span>{escape(view.status)}</span>"
        "</div>"
        "</header>"
        f'<div class="layout">{sections}</div>'
        f"{activity_section}"
        "</article>"
    )


def _timer_attributes(row: DashboardRow) -> str:
    if row.age_seconds is not None:
        return f' data-timer="age" data-seconds="{row.age_seconds:d}"'
    if row.poll_seconds is not None:
        return f' data-timer="poll" data-seconds="{row.poll_seconds:d}"'
    return ""


def _render_section(section: DashboardSection) -> str:
    rows = "".join(
        '<div class="metric">'
        f"<dt>{escape(row.label)}</dt>"
        f'<dd class="{_tone_class(row.style)}"{_timer_attributes(row)}>'
        f"{escape(row.value)}</dd>"
        "</div>"
        for row in section.rows
    )
    return (
        '<section class="section">'
        f'<h2 class="{_tone_class(section.style)}">{escape(section.title)}</h2>'
        f"<dl>{rows}</dl>"
        "</section>"
    )


def _tone_class(style: str) -> str:
    tokens = set(style.split())
    for tone in ("red", "green", "yellow", "cyan", "blue", "magenta", "dim"):
        if tone in tokens:
            return f"tone-{tone}"
    return ""
