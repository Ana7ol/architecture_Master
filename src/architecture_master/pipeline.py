"""Dark horizontal tensor diagrams of the projected computation graph."""

import re
from html import escape

from .graph import Analysis, analyze
from .model import Architecture
from .view import Card, layout, project

_BG = "#091426"
_INK = "#F2F7FF"
_MINT = "#5CF1CA"
_IRIS = "#A4ACFF"
_PEACH = "#FFB184"


def _safe(value):
    return escape(re.sub(r"[\x00-\x1f\ud800-\udfff\ufffe\uffff]", " ", value))


def _grid(rows, cols):
    # Abstract cells convey the layout of a tensor. No activation data is assumed.
    return "".join(
        f'<rect x="{x * 10}" y="{y * 10}" width="8" height="8" rx="1.5" opacity="{0.26 + ((7 * x + 3 * y + x * y) % 11) * 0.065:.2f}"/>'
        for y in range(rows)
        for x in range(cols)
    )


def _glyph(c: Card, output: bool, operations: set[str]):
    op = c.kind
    if op == "block" and c.repeat == 1:
        # Match the primitive operations of the block, independent of its label.
        if operations == {"layer_norm", "add"}:
            op = "add"
        elif operations == {"linear", "relu"}:
            op = "linear"
        elif {"matmul", "softmax"} <= operations:
            op = "mask" if "mask" in operations else "attention"
    if op in {"mask", "attention"}:
        return "".join(
            f'<rect x="{x * 11 - 37}" y="{y * 11 - 37}" width="9" height="9" rx="1.5" '
            f'opacity="{0.09 if op == "mask" and x > y else 0.96 if x == y else 0.24 + ((x * 3 + y * 5) % 7) * 0.065:.2f}"/>'
            for x in range(7)
            for y in range(7)
        )
    if op in {"layer_norm", "batch_norm", "rms_norm"}:
        return (
            '<path d="M-39 24H39M0 -33V31" stroke="currentColor" opacity=".5"/>'
            '<path d="M-38 24C-12 24 -14 -26 0 -26S12 24 38 24Z" '
            'stroke="currentColor" stroke-width="2.5" fill-opacity=".26"/>'
        )
    if op in {"add", "matmul", "mul"}:
        angle = 45 if op != "add" else 0
        return (
            f'<circle r="35" fill-opacity=".09" stroke="currentColor" stroke-width="2"/>'
            f'<circle r="28" fill="none" stroke="currentColor" stroke-opacity=".3"/>'
            f'<path transform="rotate({angle})" d="M-13 0H13M0 -13V13" stroke="currentColor" stroke-width="4" stroke-linecap="round"/>'
        )
    if op in {"relu", "sigmoid", "silu", "gelu", "tanh", "scale"}:
        line = {
            "relu": "M-33 10H0L30 -26",
            "scale": "M-30 27L30 -27",
            "silu": "M-34 10C-6 10 -12 23 0 10L32 -27",
            "gelu": "M-34 10C-6 10 -12 23 0 10L32 -27",
        }.get(op, "M-36 19C20 19 -20 -19 36 -19")
        return (
            f'<path d="M-38 10H38M0 -32V32" stroke="currentColor" opacity=".48"/>'
            f'<path d="{line}" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"/>'
        )
    if op == "linear" and not output:
        wires = "".join(f"M-31 {a}L31 {b}" for a in range(-30, 31, 15) for b in (-24, 0, 24))
        dots = "".join(
            f'<circle cx="{x}" cy="{y}" r="5"/>'
            for x, rows in [(-31, range(-30, 31, 15)), (31, (-24, 0, 24))]
            for y in rows
        )
        return f'<path d="{wires}" stroke="currentColor" stroke-width="1.2" opacity=".55"/>{dots}'
    if op in {"softmax", "log_softmax"} or output and len(c.shapes[0]) < 4:
        return "".join(
            f'<rect x="{i * 11 - 42}" y="{-h / 2}" width="8" height="{h}" rx="4" fill-opacity="{0.4 + h / 118:.2f}"/>'
            for i, h in enumerate((16, 32, 58, 78, 43, 24, 52, 21))
        )
    if op == "input" and len(c.shapes[0]) == 2:
        return '<g transform="translate(-39 -29)">' + _grid(6, 8) + "</g>"
    if c.repeat > 1 or len(c.shapes[0]) == 4:
        # Draw layered rhombi from the bottom up with beveled front edges.
        count = min(6, c.repeat) if c.repeat > 1 else 3
        parts = []
        for i in reversed(range(count)):
            y = (i - (count - 1) / 2) * 10
            parts += [
                f'<g transform="translate(0 {y})" stroke="currentColor" stroke-linejoin="round">',
                '<path d="M-46 0L0 22L46 0V5L0 27L-46 5Z" fill-opacity=".45"/>',
                '<path d="M-46 0L0 -22L46 0L0 22Z" fill="#192943"/>',
                '<path d="M-46 0L0 -22L46 0L0 22Z" fill-opacity=".16"/>',
                "</g>",
            ]
        parts += [
            f'<g transform="matrix(.72 .34 -.72 .34 0 {-(count - 1) * 5 - 20})">',
            _grid(6, 6),
            "</g>",
        ]
        return "".join(parts)
    parts = []
    for i in (2, 1, 0):
        parts.append(
            f'<g transform="matrix(1 .26 0 1 {-42 + i * 10} {-22 - i * 7})"><rect rx="4" width="64" height="56" fill="#192943" stroke="currentColor" stroke-width="1.5"/>'
        )
        if not i:
            parts.extend(['<g transform="translate(3 4)">', _grid(5, 6), "</g>"])
        parts.append("</g>")
    return "".join(parts)


def render_pipeline(
    graph: Architecture | Analysis | dict, *, depth: int | None = 0, focus: str | None = None
) -> str:
    """Render a left-to-right graph with skip connections and illustrated operators."""
    from .render import _text

    analysis = graph if isinstance(graph, Analysis) else analyze(graph)
    view = project(analysis, depth, focus)
    cards = view.cards
    grid = layout(cards)
    gap = 220
    extra = 22 * (max(len(c.shapes) for c in cards.values()) - 1)
    row_h = 210 + extra
    width = max(700, len(grid.rows) * gap + 54)
    height = 108 + row_h * max(map(len, grid.rows))
    pos = {
        key: (
            width // 2 + (i - (len(grid.rows) - 1) / 2) * gap,
            (height + 56 - extra) // 2 + (j - (len(row) - 1) / 2) * row_h,
        )
        for i, row in enumerate(grid.rows)
        for j, key in enumerate(row)
    }
    palette = {
        k: _PEACH if k in view.outputs else _MINT if c.kind == "input" else _IRIS
        for k, c in cards.items()
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{_safe(view.title)}</title>",
        '<defs><pattern id="dots" width="18" height="18" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r=".75" fill="#9FC5FF" opacity=".13"/></pattern></defs>',
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>',
        f'<rect y="88" width="{width}" height="{height - 88}" fill="url(#dots)"/>',
        _text(39, 30, view.subtitle.upper(), 12, _MINT, 700, mono=True, limit=width - 395),
        _text(38, 65, view.title, 30, _INK, 700, limit=width - 395),
        f'<path d="M38 88H{width - 38}" stroke="#2B405D"/>',
    ]
    for offset, label, color in [
        (315, "Input", _MINT),
        (230, "Operation", _IRIS),
        (110, "Output", _PEACH),
    ]:
        parts.append(f'<circle cx="{width - offset}" cy="51" r="4.5" fill="{color}"/>')
        parts.append(_text(width - offset + 12, 56, label, 14, "#C8D6EA", 600))
    ports = {}
    for k, c in cards.items():
        incoming = sorted(c.inputs, key=lambda src: pos[grid.routes[src, k][-2]][1])
        for i, src in enumerate(incoming):
            ports[src, k] = (i - (len(incoming) - 1) / 2) * min(21, 58 / len(incoming))
    for (src, dst), route in grid.routes.items():
        x, y = pos[src]
        x += 58
        path = f"M{x} {y}"
        for waypoint in route[1:]:
            nx, ny = pos[waypoint]
            if waypoint == dst:
                nx -= 67
                ny += ports[src, dst]
            mid = (x + nx) / 2
            path += f" C{mid} {y} {mid} {ny} {nx} {ny}"
            x, y = nx, ny
        parts.extend(
            [
                f'<g data-from="{src}" data-to="{dst}">',
                f'<path d="{path}" fill="none" stroke="{_BG}" stroke-width="7"/>',
                f'<path d="{path}" fill="none" stroke="{palette[src]}" stroke-width="1.8" opacity=".78"/>',
                f'<path d="M{x - 1} {y - 5}l10 5-10 5Z" fill="{palette[src]}"/></g>',
            ]
        )
    for k, c in cards.items():
        x, y = pos[k]
        color = palette[k]
        label = c.label + (f" ×{c.repeat}" if c.repeat > 1 else "")
        operations = (
            {analysis.nodes[n].op for n in analysis.members[c.details]}
            if c.kind == "block"
            else set()
        )
        parts.extend(
            [
                f'<g data-node="{k}" transform="translate({x} {y})" color="{color}" fill="{color}">',
                f"<title>{_safe(c.details)}</title>",
                _glyph(c, k in view.outputs, operations),
                _text(0, 77, label, 18, _INK, 700, anchor="middle", limit=gap - 22),
            ]
        )
        for j, shape in enumerate(c.shapes):
            parts.append(
                _text(
                    0,
                    100 + j * 22,
                    " × ".join(map(str, shape)),
                    14,
                    color,
                    mono=True,
                    anchor="middle",
                    limit=gap - 22,
                )
            )
        if c.context:
            parts.append(_text(0, -68, c.context, 12, "#9DB4D1", anchor="middle", limit=gap - 22))
        parts.append("</g>")
    return "\n".join([*parts, "</svg>"])
