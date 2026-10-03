from __future__ import annotations

from html import escape

from .dashboard_view import DashboardSection, DashboardView

_REFRESH_SECONDS = 900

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


def render_dashboard_page(
    view: DashboardView | None,
    *,
    bg: str | None = None,
    message: str = "There is no active session",
) -> str:
    """Render a responsive, auto-refreshing page without scripts or I/O."""
    page_class = {
        "dark": "bg-dark",
        "light": "bg-light",
    }.get(bg, "bg-auto")

    if view is None:
        content = (
            '<section class="empty">'
            '<div class="empty-card">'
            '<div class="empty-mark" aria-hidden="true">'
            '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="3" y="3" width="18" height="18" rx="4" />'
            '<path d="M7 14l3-4 4 5 3-5" />'
            "</svg>"
            "</div>"
            '<p class="eyebrow">Trading session</p>'
            f"<h1>{escape(message)}</h1>"
            '<p class="subtitle">'
            "Session details will appear here when available."
            "</p>"
            "</div>"
            "</section>"
        )
    else:
        sections = "".join(_render_section(section) for section in view.sections)
        activity = "".join(
            "<li>"
            f"<time>{escape(timestamp)}</time>"
            f'<span class="{_tone_class(style)}">{escape(text)}</span>'
            "</li>"
            for timestamp, text, style in view.activity
        )

        activity_section = (
            '<section class="activity" aria-labelledby="activity-title">'
            '<div class="activity-heading">'
            '<h2 id="activity-title">Recent activity</h2>'
            '<span class="timezone">UTC</span>'
            "</div>"
            f"<ul>{activity}</ul>"
            "</section>"
            if activity
            else ""
        )

        content = (
            "<header>"
            '<div class="heading">'
            '<p class="eyebrow">Trading session</p>'
            f"<h1>{escape(view.title)}</h1>"
            f'<p class="subtitle">{escape(view.subtitle)}</p>'
            "</div>"
            f'<div class="status {_tone_class(view.status_style)}">'
            f"<span>{escape(view.status)}</span>"
            "</div>"
            "</header>"
            f'<div class="layout">{sections}</div>'
            f"{activity_section}"
        )

    return f"""<!doctype html>
<html lang="en" class="{page_class}">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="robots" content="noindex, nofollow">
    <meta http-equiv="refresh" content="{_REFRESH_SECONDS}">
    <title>Trading session</title>
    <style>{_CSS}</style>
</head>
<body>
    <main>
        {content}
        <footer class="page-footer">
            Automatically refreshes every {_REFRESH_SECONDS} seconds
        </footer>
    </main>
</body>
</html>
"""


def _render_section(section: DashboardSection) -> str:
    rows = "".join(
        '<div class="metric">'
        f"<dt>{escape(row.label)}</dt>"
        f'<dd class="{_tone_class(row.style)}">{escape(row.value)}</dd>'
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
    # Only known classes reach markup; never interpolate arbitrary style text.
    tokens = set(style.split())
    for tone in ("red", "green", "yellow", "cyan", "blue", "magenta", "dim"):
        if tone in tokens:
            return f"tone-{tone}"
    return ""
