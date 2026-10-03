from __future__ import annotations

from html import escape

from .dashboard_view import DashboardSection, DashboardView

_REFRESH_SECONDS = 10

_LIGHT_VARIABLES = """
    color-scheme: light;
    --background: #f8fafc;
    --foreground: #172033;
    --muted: #526074;
    --separator: #dbe2ea;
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
    --background: #080b10;
    --foreground: #e5e7eb;
    --muted: #a0aec0;
    --separator: #263244;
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

body {
    margin: 0;
    background: var(--background);
    color: var(--foreground);
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    line-height: 1.5;
}

main {
    width: 100%;
    max-width: 64rem;
    margin-inline: auto;
    padding: clamp(1rem, 3vw, 2rem);
}

header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem 1.5rem;
    margin-bottom: 2rem;
}

.heading {
    flex: 1 1 20rem;
    min-width: 0;
}

h1 {
    margin: 0;
    font-size: clamp(1.15rem, 2.4vw, 1.65rem);
    overflow-wrap: anywhere;
}

.subtitle {
    margin: 0.5rem 0 0;
    color: var(--muted);
    font-size: 0.875rem;
    overflow-wrap: anywhere;
}

.status {
    padding-top: 0.2rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}

.layout {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 2rem;
}

.section {
    min-width: 0;
}

.section:last-child {
    grid-column: 1 / -1;
}

h2 {
    margin: 0 0 0.75rem;
    font-size: 1rem;
    font-weight: 650;
}

dl {
    margin: 0;
}

.metric {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
    gap: 0.5rem 1rem;
    padding-block: 0.65rem;
    border-bottom: 1px solid var(--separator);
}

.metric:last-child {
    border-bottom: 0;
}

dt {
    color: var(--muted);
    font-size: 0.875rem;
    overflow-wrap: anywhere;
}

dd {
    min-width: 0;
    margin: 0;
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}

.activity {
    margin-top: 2rem;
}

.activity ul {
    margin: 0;
    padding: 0;
    list-style: none;
}

.activity li {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    gap: 1rem;
    padding-block: 0.4rem;
}

.activity time {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
}

.activity span {
    overflow-wrap: anywhere;
}

.empty {
    min-height: 75vh;
    display: grid;
    place-items: center;
    text-align: center;
}

.empty h1 {
    font-size: clamp(1.75rem, 6vw, 3.25rem);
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
        column-gap: 3rem;
    }
}

@media (max-width: 30rem) {
    .metric {
        grid-template-columns: minmax(0, 1fr);
        gap: 0.2rem;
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
    """Render a responsive page from display data, without scripts or I/O."""
    page_class = {
        "dark": "bg-dark",
        "light": "bg-light",
    }.get(bg, "bg-auto")

    if view is None:
        content = f'<section class="empty"><h1>{escape(message)}</h1></section>'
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
            '<section class="activity">'
            "<h2>Recent activity · UTC</h2>"
            f"<ul>{activity}</ul>"
            "</section>"
            if activity
            else ""
        )

        content = (
            "<header>"
            '<div class="heading">'
            f"<h1>{escape(view.title)}</h1>"
            f'<p class="subtitle">{escape(view.subtitle)}</p>'
            "</div>"
            f'<div class="status {_tone_class(view.status_style)}">'
            f"{escape(view.status)}"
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
