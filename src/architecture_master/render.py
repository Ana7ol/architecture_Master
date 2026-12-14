"""Original, deterministic SVG. Only the validated graph supplies diagram content."""

import re
from html import escape
from pathlib import Path
from unicodedata import east_asian_width

from .graph import Analysis, analyze
from .model import Architecture
from .view import Card, View, layout, project


def _xml(value: str) -> str:
    """PDF extractors can leave non-XML control characters even in tooltips."""
    return escape(re.sub(r"[\x00-\x1f\ud800-\udfff\ufffe\uffff]", " ", value))


def _text(x, y, value, size, color, weight=400, *, mono=False, anchor="start", limit=None):
    value = str(value)
    if limit:
        units = sum(1 if east_asian_width(c) in ("W", "F") or c in "MW@" else 0.64 for c in value)
        size = min(size, round(limit / max(1, units), 2))
    face = "Menlo,DejaVu Sans Mono,monospace" if mono else "Arial,DejaVu Sans,sans-serif"
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{face}" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}">{_xml(value)}</text>'
    )


def _icon(kind: str) -> str:
    if kind == "input":
        return '<path d="M2 5h20v14H2zM9 5v14m6-14v14M2 12h20"/>'
    if kind == "block":
        return '<path d="M1 7l11-5 11 5-11 5zM1 12l11 5 11-5M1 17l11 5 11-5"/>'
    if kind in {"add", "matmul"}:
        symbol = "M7 12h10M12 7v10" if kind == "add" else "M8 8l8 8M16 8l-8 8"
        return f'<circle cx="12" cy="12" r="10"/><path d="{symbol}"/>'
    if kind in {"linear", "embedding", "conv2d"}:
        return '<path d="M3 19V5h5v14zm7-2V7h5v10zm7-2V9h5v6z"/>'
    if kind in {"reshape", "permute", "concat", "flatten"}:
        return '<path d="M3 6h17l-4-4M20 6l-4 4M21 18H4l4-4M4 18l4 4"/>'
    return '<path d="M2 19h4c8 0 4-14 12-14h4M3 4v3m17 10v3"/>'


def _card(key: str, card: Card, x, y, w, h, terminal: bool):
    # Three semantic palettes distinguish data, transformations and merges.
    bg, border, ink, accent = "#ffffff", "#c5d0dc", "#152945", "#46617b"
    if card.kind == "input":
        bg, border, accent = "#e7f7f4", "#89c9be", "#116e64"
    elif card.kind in {"block", "linear", "conv2d", "embedding"}:
        bg, border, accent = "#eef1ff", "#b4c1f3", "#3a50ad"
    elif card.kind in {"add", "matmul", "concat"}:
        bg, border, accent = "#fff3e3", "#e7b784", "#9d4817"
    if terminal:
        bg, border, ink, accent = "#192f50", "#192f50", "#ffffff", "#a9e3da"

    left, top = x - w // 2, y - h // 2
    parts = [
        f'<g data-node="{key}" transform="translate({left} {top})">',
        f"<title>{_xml(card.details)}</title>",
        f'<rect width="{w}" height="{h}" rx="11" stroke="{border}" stroke-width="1.4" fill="{bg}"/>',
        f'<g transform="translate(15 {h // 2 - 12})" stroke="{accent}" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">',
        _icon(card.kind),
        "</g>",
    ]
    right = w - 13
    if card.repeat > 1:
        badge = f"×{card.repeat}"
        badge_w = max(34, 13 + 9 * len(badge))
        right -= badge_w
        parts.extend(
            [
                f'<rect x="{right}" y="{h // 2 - 13}" width="{badge_w}" height="26" rx="6" fill="{accent}"/>',
                _text(right + badge_w // 2, h // 2 + 5, badge, 14, bg, 700, anchor="middle"),
            ]
        )
        right -= 8
    line = h // 2 - 3 - 10 * (len(card.shapes) - 1) + (9 if card.context else 0)
    if card.context:
        parts.append(_text(53, line - 21, card.context.upper(), 10, accent, 700, limit=right - 53))
    parts.append(_text(53, line, card.label, 16, ink, 700, limit=right - 53))
    for shape in card.shapes:
        line += 21
        dims = " × ".join(str(d) for d in shape)
        parts.append(_text(53, line, dims, 13, accent, mono=True, limit=right - 53))
    parts.append("</g>")
    return "".join(parts)


def _draw(view: View) -> str:
    grid = layout(view.cards)
    columns = max(len(row) for row in grid.rows)
    card_width = 354 if columns == 1 else 286 if columns == 2 else 260
    pitch = card_width + 38
    width = max(470, pitch * columns + 38)
    centers, heights = {}, {}
    cursor = 113
    for row in grid.rows:
        for key in row:
            if key in view.cards:
                c = view.cards[key]
                heights[key] = 68 + 18 * bool(c.context) + 22 * (len(c.shapes) - 1)
            else:
                heights[key] = 0
        row_h = max(heights[k] for k in row)
        for i, key in enumerate(row):
            centers[key] = (width // 2 + (2 * i - len(row) + 1) * pitch // 2, cursor + row_h // 2)
        cursor += row_h + 44
    height = cursor - 6
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{_xml(view.title)}</title>",
        (
            '<defs><pattern id="dots" width="18" height="18" patternUnits="userSpaceOnUse">'
            '<circle cx="2" cy="2" r="0.85" fill="#dbe4ed"/></pattern></defs>'
        ),
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        f'<rect y="88" width="{width}" height="{height - 88}" fill="url(#dots)"/>',
        _text(36, 31, view.subtitle.upper(), 11, "#167467", 700, limit=width - 72),
        _text(35, 67, view.title, 28, "#142d4b", 700, limit=width - 72),
        f'<path d="M36 86H{width - 36}" stroke="#cdd7e3"/>',
    ]
    arrivals = {}
    for key, card in view.cards.items():
        # Distinct arrowheads at merges preserve the number of input branches.
        sources = sorted(card.inputs, key=lambda src: centers[grid.routes[src, key][-2]][0])
        for i, src in enumerate(sources):
            arrivals[src, key] = (2 * i - len(sources) + 1) * min(
                27, (card_width - 32) // (2 * len(sources))
            )
    for (src, dst), route in grid.routes.items():
        x, y = centers[src]
        y += heights[src] // 2
        path = f"M{x} {y}"
        for waypoint in route[1:]:
            nx, ny = centers[waypoint]
            if waypoint == dst:
                nx += arrivals[src, dst]
                ny -= heights[dst] // 2 + 9
            mid = (ny + y) // 2
            path += f" C{x} {mid} {nx} {mid} {nx} {ny}"
            x, y = nx, ny
        parts.append(
            f'<g data-from="{src}" data-to="{dst}"><path d="{path}" fill="none" stroke="#516987" stroke-width="1.9"/>'
            f'<path d="M{x - 5} {y - 1}h10l-5 9z" fill="#516987"/></g>'
        )
    for key, card in view.cards.items():
        parts.append(_card(key, card, *centers[key], card_width, heights[key], key in view.outputs))
    return "\n".join([*parts, "</svg>"])


def render_svg(
    graph: Architecture | Analysis | dict,
    *,
    depth: int | None = 0,
    focus: str | None = None,
    style: str = "flow",
) -> str:
    """Draw blocks by default. Set depth=None for every operation."""
    result = graph if isinstance(graph, Analysis) else analyze(graph)
    if style == "pipeline":
        from .pipeline import render_pipeline

        return render_pipeline(result, depth=depth, focus=focus)
    if style == "volumes":
        from .volumes import render_volumes

        return render_volumes(result, depth=depth, focus=focus)
    if style != "flow":
        raise ValueError("choose flow, pipeline or volumes")
    return _draw(project(result, depth, focus))


def to_png(svg: str) -> bytes:
    """Rasterize an internally generated SVG, bounding large exports."""
    import resvg_py

    width, height = map(int, re.search(r'width="(\d+)" height="(\d+)"', svg).groups())
    zoom = min(1.5, 12000 / max(width, height), (24_000_000 / (width * height)) ** 0.5)
    return resvg_py.svg_to_bytes(svg_string=svg, zoom=zoom)


def render(
    graph: Architecture | Analysis | dict,
    output: Path | str,
    *,
    depth: int | None = 0,
    focus: str | None = None,
    style: str = "flow",
) -> Path:
    """Choose a renderer by output extension. Static exports can use the volumes style."""
    output = Path(output)
    suffix = output.suffix.lower()
    if suffix in (".html", ".mp4") and style != "flow":
        raise ValueError("pipeline and volumes require SVG or PNG output")
    if suffix == ".mp4":
        from .motion import render_movie

        return render_movie(graph, output, depth=depth, focus=focus)
    if suffix == ".html":
        from .explorer import render_html

        data = render_html(graph, depth=depth, focus=focus).encode()
    elif suffix in (".svg", ".png"):
        svg = render_svg(graph, depth=depth, focus=focus, style=style)
        data = to_png(svg) if suffix == ".png" else svg.encode()
    else:
        raise ValueError("choose a .svg, .png, .html or .mp4 output")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_bytes(data)
    return output
