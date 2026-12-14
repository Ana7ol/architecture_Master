"""A horizontal projection for channel-first convolutional pipelines."""

import re
from dataclasses import dataclass
from html import escape
from math import log2

from .graph import Analysis, analyze, order
from .model import Architecture
from .shapes import Tensor, require
from .view import Card, project

# Bright, midtone and dark surfaces of each extruded stack.
_PALETTE = (
    ("#A8F0E3", "#41C0B0", "#137E7A"),
    ("#A4E8FA", "#3CAFD6", "#146F9E"),
    ("#A1D4FF", "#508FE6", "#285AB4"),
    ("#B6BCFF", "#747AE1", "#4949AF"),
    ("#D2B9FB", "#9E78DB", "#6742A1"),
    ("#FFCEA7", "#F78A5D", "#BD4F2D"),
)
_INK = "#142B44"


@dataclass(frozen=True)
class _Solid:
    # Screen projection of width, height and the channel axis, in SVG units.
    w: int
    h: int
    d: int
    slices: int
    palette: int

    @property
    def top(self):
        return round((self.h + 0.42 * self.w + 0.28 * self.d) / 2)


def _length(n):
    return log2(n) if isinstance(n, int) else 4


def _title(value: str) -> str:
    clean = re.sub(r"[\x00-\x1f\ud800-\udfff\ufffe\uffff]", " ", value)
    return f"<title>{escape(clean)}</title>"


def _solid(shape: Tensor, maximum: float, color: int) -> _Solid:
    if len(shape) == 2:
        n = shape[1]
        height = round(80 + 10 * min(10, _length(n)))
        return _Solid(19, height, 11, 1, 5 if color == 5 else 4)
    _, c, h, w = shape

    # Compress powers of two while preserving the contrast of successive stages.
    def spatial(n):
        return 30 + 138 * 2 ** (max(-24, _length(n) - maximum) / 2.5)

    channels = min(10, _length(c))
    return _Solid(
        round(0.55 * spatial(w)),
        round(spatial(h)),
        round(7 + 11 * channels),
        min(c, 10, round(2 + 0.85 * channels)) if isinstance(c, int) else 5,
        color,
    )


def _faces(s: _Solid, shape: Tensor, rgb: bool) -> str:
    """Oblique projection. Draw back to front so each slice occludes the next."""
    w, h, d = s.w, s.h, s.d
    rise = round(0.42 * w)
    gap = 7 if rgb else 1.5
    step = (d + gap) / s.slices
    thick = round(step - gap, 2)
    up = round(0.28 * thick, 2)
    parts = [
        f'<g transform="translate({-(w + d) / 2} {(-h - rise + 0.28 * d) / 2})" stroke-linejoin="round">'
    ]
    for i in reversed(range(s.slices)):
        u = round(i * step, 2)
        index = (1, 0, 5)[i] if rgb else s.palette
        light, _, dark = _PALETTE[index]
        parts += [
            f'<g transform="translate({u} {round(-0.28 * u, 2)})" stroke="{dark}" stroke-width=".85">',
            f'<path fill="url(#side{index})" d="M{w} {rise}l{thick} {-up}v{h}l{-thick} {up}Z"/>',
            f'<path fill="{light}" d="M0 0l{thick} {-up}l{w} {rise}l{-thick} {up}Z"/>',
            f'<g transform="matrix(1 {rise / w:.5f} 0 1 0 0)">',
            f'<rect width="{w}" height="{h}" fill="url(#face{index})"/>',
        ]
        if i == 0:
            if len(shape) == 2:
                rows = min(16, shape[1]) if isinstance(shape[1], int) else 10
                cols = 1
            else:
                rows, cols = max(2, round(h / 13)), max(2, round(w / 7))
                if isinstance(shape[2], int):
                    rows = min(rows, shape[2])
                if isinstance(shape[3], int):
                    cols = min(cols, shape[3])
            lines = [f"M0 {h * y / rows:.2f}h{w}" for y in range(1, rows)]
            lines += [f"M{w * x / cols:.2f} 0v{h}" for x in range(1, cols)]
            if lines:
                parts.append(
                    f'<path d="{"".join(lines)}" stroke="white" stroke-opacity=".62" stroke-width=".85"/>'
                )
        parts.append("</g></g>")
    return "".join([*parts, "</g>"])


def _defs():
    parts = [
        '<defs><radialGradient id="shade"><stop stop-color="#15365B" stop-opacity=".14"/>',
        '<stop offset="1" stop-color="#15365B" stop-opacity="0"/></radialGradient>',
    ]
    for i, (light, mid, dark) in enumerate(_PALETTE):
        for side, a, b in (("face", light, mid), ("side", mid, dark)):
            parts.append(
                f'<linearGradient id="{side}{i}" x2="0.35" y2="1"><stop stop-color="{a}"/>'
                f'<stop offset="1" stop-color="{b}"/></linearGradient>'
            )
    return "".join([*parts, "</defs>"])


def _chain(cards: dict[str, Card]) -> list[str]:
    keys = order({k: c.inputs for k, c in cards.items()})
    for i, key in enumerate(keys):
        card = cards[key]
        require(
            card.inputs == keys[max(0, i - 1) : i] and len(card.shapes) == 1,
            "Volumes need one chain of tensors. Collapse branches or focus on a linear block.",
        )
        require(
            len(card.shapes[0]) in (2, 4),
            f"{key}: volumes need [B,C,H,W] feature maps or [B,F] vectors",
        )
    return keys


def render_volumes(
    graph: Analysis | dict | Architecture, *, depth: int | None = 0, focus: str | None = None
) -> str:
    """Render a linear CNN view as a series of feature stacks and vectors."""
    from .render import _text

    view = project(graph if isinstance(graph, Analysis) else analyze(graph), depth, focus)
    keys = _chain(view.cards)
    shapes = [view.cards[k].shapes[0] for k in keys]
    maximum = max((_length(dim) for shape in shapes for dim in shape[2:]), default=0)
    solids = []
    skip_rgb = int(
        len(shapes[0]) == 4 and shapes[0][1] == 3 and view.cards[keys[0]].kind == "input"
    )
    for i, shape in enumerate(shapes):
        palette = round(4 * max(0, i - skip_rgb) / max(1, len(keys) - 2 - skip_rgb))
        solids.append(_solid(shape, maximum, 5 if i == len(keys) - 1 else palette))
    pitch = max(198, max(s.w + s.d + 58 for s in solids))
    width = max(640, 52 + len(keys) * pitch)
    half = max(s.top for s in solids)
    center = 126 + half
    base = center + half + 46
    has_context = any(c.context for c in view.cards.values())
    height = base + 64 + (22 if has_context else 0)
    legend = []
    if any(len(s) == 4 for s in shapes):
        legend.append("B × C × H × W")
    if any(len(s) == 2 for s in shapes):
        legend.append("B × F")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        _title(view.title),
        "<desc>Feature maps and vectors in data-flow order. Slices and grid cells are schematic. Labels give exact tensor shapes.</desc>",
        _defs(),
        f'<rect width="{width}" height="{height}" fill="white"/>',
        _text(42, 49, view.title, 28, _INK, 700, limit=width - 360),
        _text(width - 42, 46, "  /  ".join(legend), 15, "#465F79", 600, anchor="end"),
        f'<path d="M42 70H{width - 42}" stroke="#DCE4EC"/>',
    ]
    xs = [width / 2 + pitch * (i - (len(keys) - 1) / 2) for i in range(len(keys))]
    for i, (key, x, s, shape) in enumerate(zip(keys, xs, solids, shapes)):
        card = view.cards[key]
        vector = len(shape) == 2
        label = card.label + (f" ×{card.repeat}" if card.repeat > 1 else "")
        dims = " × ".join(map(str, shape))
        if i:
            prev = solids[i - 1]
            left = xs[i - 1] + (prev.w + prev.d) / 2 + 12
            right = x - (s.w + s.d) / 2 - 12
            parts += [
                f'<g data-from="{keys[i - 1]}" data-to="{key}" fill="#536B87">',
                f'<path d="M{left} {center}H{right - 6}" stroke="#536B87" stroke-width="1.8"/>',
                f'<path d="M{right} {center}l-9 -4.5v9Z"/></g>',
            ]
        top = center - s.top
        units = "feature" if shape[1] == 1 else "features"
        annotation = f"{shape[1]} {units}" if vector else f"{shape[2]} × {shape[3]}"
        parts += [
            f'<g data-node="{key}" data-shape="{dims}" transform="translate({x} 0)">',
            _title(f"{label} · {dims} · {card.details}"),
            _text(0, top - 18, annotation, 15, "#43617F", 600, anchor="middle", limit=pitch - 20),
            f'<ellipse cx="0" cy="{center + s.top + 10}" rx="{(s.w + s.d) * 0.60}" ry="8" fill="url(#shade)"/>',
            f'<g transform="translate(0 {center})">',
            _faces(s, shape, i < skip_rgb),
            "</g>",
            _text(0, base, label, 16, _INK, 700, anchor="middle", limit=pitch - 14),
            _text(0, base + 25, dims, 14, "#3E5570", mono=True, anchor="middle", limit=pitch - 10),
        ]
        if card.context:
            parts.append(
                _text(0, base + 47, card.context, 13, "#61728B", anchor="middle", limit=pitch - 14)
            )
        parts.append("</g>")
    return "\n".join([*parts, "</svg>"])
