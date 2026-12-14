"""Generate the repository preview from the MNIST graph with the base installation.

Run python scripts/social_preview.py from a checkout with Architecture Master installed.
"""

import io
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import resvg_py
from PIL import Image

from architecture_master import analyze

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "social.png"
WIDTH, HEIGHT = 1280, 640
MINT, IRIS, INK = "#5CF1CA", "#A4ACFF", "#F2F7FF"


def text(x, y, value, size, color=INK, *, bold=False, mono=False, anchor="start"):
    face = (
        "Menlo,DejaVu Sans Mono,monospace"
        if mono
        else "Helvetica Neue,Arial,DejaVu Sans,sans-serif"
    )
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{face}" '
        f'font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">'
        f"{escape(str(value))}</text>"
    )


def tensor(channels, rows, columns):
    """Explode the first four channels, then compress the rest into fine stripes."""
    cx, cy = 941, 224
    dx, dy = 201, 88
    distance = 216
    tiles = [MINT, "#8BC9FF", IRIS, "#8F93FF", "#7979E9"]
    # Opaque backing keeps the page's dot pattern out of the side faces.
    yield (
        f'<path d="M{cx - dx} {cy + 127}l{dx} {dy} {dx} {-dy}v{distance - 127}'
        f'l{-dx} {dy} {-dx} {-dy}Z" fill="#10233F"/>'
    )
    # Position and count come from the shape. The tile colors are illustrative.
    for i in reversed(range(channels)):
        lift = (0, 46, 81, 108)[i] if i < 4 else 127 + (i - 4) * (distance - 127) / (channels - 5)
        y = cy + lift
        t = 5 if i <= 4 else 1.7
        yield f'<g transform="translate({cx} {y:.2f})">'
        for side, color in ((-1, "violet"), (1, "teal")):
            yield (
                f'<path d="M0 {dy}L{side * dx} 0v{t}L0 {dy + t}Z" '
                f'fill="url(#{color})" opacity="{1 - 0.62 * i / channels:.3f}" />'
            )
            if i > 4 and i % 4 == 0:
                yield f'<path d="M0 {dy}L{side * dx} 0" stroke="#091426" opacity=".35"/>'
        if i <= 4:
            yield (
                f'<path d="M0 {-dy}L{dx} 0L0 {dy}L{-dx} 0Z" '
                f'fill="#10233F" stroke="{MINT if i == 0 else IRIS}" stroke-width="1.7"/>'
            )
            yield (
                f'<g transform="matrix({dx / columns} {dy / columns} {-dx / rows} '
                f'{dy / rows} 0 {-dy})" fill="{tiles[i]}">'
            )
            for r in range(rows):
                for c in range(columns):
                    wave = (math.cos(c * 0.63 + i * 0.85) + math.sin(r * 0.8 - c * 0.42)) / 2
                    yield (
                        f'<rect x="{c + 0.04}" y="{r + 0.04}" width=".92" height=".92" '
                        f'rx=".09" opacity="{0.66 + 0.33 * wave:.2f}"/>'
                    )
            yield "</g>"
        yield "</g>"

    for side, count in ((-1, rows), (1, columns)):
        x = side * dx
        yield (
            f'<path d="M{cx} {cy - dy - 14}l{x} {dy}m0 6v-12" '
            f'stroke="#A1BEDE" stroke-width="2" fill="none"/>'
        )
        yield text(cx + x * 0.55, cy - dy * 0.45 - 28, count, 26, MINT, mono=True, anchor="middle")
    yield f'<path d="M{cx} {cy - dy - 20}v12" stroke="#A1BEDE" stroke-width="2"/>'
    yield (
        f'<path d="M{cx + dx + 17} {cy}h16m-8 0v{distance}m-8 0h16" '
        f'stroke="#A1BEDE" stroke-width="2" fill="none"/>'
    )
    yield text(cx + dx + 37, cy + distance / 2 + 9, channels, 26, IRIS, mono=True)


def artwork():
    model = analyze(json.loads((ROOT / "examples/gallery/mnist.json").read_text(encoding="utf-8")))
    flat = next(node for node in model.nodes.values() if node.op == "flatten")
    batch, *dimensions = model.shapes[flat.inputs[0]]
    if (
        len(dimensions) != 3
        or dimensions[0] < 6
        or model.shapes[flat.id]
        != (
            batch,
            math.prod(dimensions),
        )
    ):
        raise ValueError("The preview needs an NCHW tensor flattened after the batch axis.")
    source = flat.evidence.split(" ", 1)[0]
    yield f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}">
    <defs>
      <radialGradient id="glow" cx="73%" cy="47%" r="58%">
        <stop stop-color="#203D64"/><stop offset="1" stop-color="#091426"/>
      </radialGradient>
      <linearGradient id="teal">
        <stop stop-color="#207A84"/><stop offset="1" stop-color="{MINT}"/>
      </linearGradient>
      <linearGradient id="violet">
        <stop stop-color="#A59EFF"/><stop offset="1" stop-color="#4F54C3"/>
      </linearGradient>
      <pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse">
        <circle cx="7" cy="7" r="1.3" fill="#AAC9F2" opacity=".19"/>
      </pattern>
    </defs>
    <rect width="1280" height="640" fill="url(#glow)"/>
    <rect x="650" width="630" height="640" fill="url(#dots)"/>
    """
    for index, color in enumerate(("#5078AD", IRIS, MINT)):
        yield f'<path d="M64 {93 - index * 11}l25 -12 25 12-25 12Z" fill="{color}"/>'
    yield text(130, 95, "Architecture Master", 37, bold=True)
    yield text(1214, 90, source, 24, "#C6D9F0", mono=True, anchor="end")
    yield text(60, 256, "Model diagrams", 74, bold=True)
    yield text(60, 341, "from code.", 74, MINT, bold=True)
    yield text(64, 426, "Trace the forward pass.", 36, "#D3E0F4")
    yield text(64, 474, "Inspect tensor shapes.", 36, "#D3E0F4")
    yield text(65, 586, "Python   /   CLI   /   MCP", 25, IRIS, mono=True, bold=True)
    yield from tensor(*dimensions)
    yield text(875, 587, "Flatten", 28, "#C6D9F0", anchor="end")
    yield '<path d="M895 578h48m-10 -10 10 10-10 10" stroke="#D3E0F4" stroke-width="3" fill="none"/>'
    yield text(965, 589, f"{model.shapes[flat.id][-1]:,}", 40, MINT, bold=True, mono=True)
    yield "</svg>"


def main():
    png = resvg_py.svg_to_bytes(svg_string="".join(artwork()), zoom=2)
    image = (
        Image.open(io.BytesIO(png)).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    )
    OUT.parent.mkdir(exist_ok=True, parents=True)
    image.save(OUT, optimize=True)
    print(f"{OUT.relative_to(ROOT)}  {WIDTH} × {HEIGHT}  {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
