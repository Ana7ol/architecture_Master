"""Film the validated graph with the optional Manim Community Cairo renderer."""

import math
import re
import shutil
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .graph import Analysis, analyze
from .model import Architecture
from .view import Card, View, layout, project

_LOCK = Lock()  # Manim's config is process-wide.
_BG = "#091222"
_INK = "#EDF4FF"
_DIM = "#9EAFCA"
_MINT = "#57E6CA"
_BLUE = "#77AEFF"
_GOLD = "#FFCA74"
_LILAC = "#BF9AFF"


def _pages(count: int) -> list[range]:
    """Frame at most five stages, carrying the last stage into the next shot."""
    shots = max(1, math.ceil((count - 1) / 4))
    cuts = [round(i * (count - 1) / shots) for i in range(shots + 1)]
    return [range(a, b + 1) for a, b in pairwise(cuts)]


def _dimensions(card: Card) -> str:
    return "  /  ".join(" × ".join(map(str, shape)) for shape in card.shapes)


def _caption(cards: list[Card]) -> str:
    return "    ·    ".join(c.label + (f" ×{c.repeat}" if c.repeat > 1 else "") for c in cards)


class _Film:
    def __init__(self, m, view: View):
        self.m = m
        self.view = view
        self.grid = layout(view.cards)
        self.total = len(self.grid.rows)
        self.source = {k: src for (src, _), route in self.grid.routes.items() for k in route[1:-1]}
        self.colors = {}
        for row in self.grid.rows:
            for j, key in enumerate(row):
                if key not in view.cards:
                    continue
                kind = view.cards[key].kind
                color = (_BLUE, _LILAC, _MINT)[j % 3]
                if key in view.outputs:
                    color = _GOLD
                elif kind == "input":
                    color = _MINT
                elif kind in {"matmul", "add", "softmax", "log_softmax"}:
                    color = _LILAC
                self.colors[key] = color

    def text(self, value, size, width, color=_INK, bold=False, mono=False):
        # Plain Pango text only. Never interpolate supplied strings into TeX or markup.
        value = re.sub(r"[\x00-\x1f\ud800-\udfff\ufffe\uffff]", " ", value).strip() or "–"
        text = self.m.Text(
            value,
            font="monospace" if mono else "sans-serif",
            font_size=size,
            color=color,
            weight="BOLD" if bold else "NORMAL",
        )
        if text.width > width:
            text.scale_to_fit_width(width)
        return text

    def tensor(self, card: Card, color: str):
        """Draw a schematic axonometric tensor from planes, facets and cells."""
        m = self.m
        art = m.VGroup()
        if card.kind in {"add", "matmul"}:
            rim = m.Circle(radius=0.38, color=color, stroke_width=2, fill_opacity=0.13)
            mark = m.VGroup(
                m.Line(0.17 * m.LEFT, 0.17 * m.RIGHT),
                m.Line(0.17 * m.UP, 0.17 * m.DOWN),
            ).set_stroke(color, width=3)
            if card.kind == "matmul":
                mark.rotate(m.PI / 4)
            return m.VGroup(rim, mark)
        layers = min(6, card.repeat) if card.repeat > 1 else min(3, len(card.shapes[0]) - 1)
        layers = max(1, layers)

        # Oblique parallel projection, with the highest-index plate behind the rest.
        def point(u, v, z=0):
            return (0.87 * u + 0.38 * z) * m.RIGHT + (0.69 * v - 0.19 * u + 0.31 * z) * m.UP

        def plate(x, y, w, h, z=0, **kwargs):
            return m.Polygon(
                point(x, y, z),
                point(x + w, y, z),
                point(x + w, y + h, z),
                point(x, y + h, z),
                **kwargs,
            )

        for i in reversed(range(layers)):
            z = i * min(0.52, 0.8 / max(1, layers - 1))
            art.add(
                plate(
                    0,
                    0,
                    1,
                    1,
                    z,
                    stroke_color=color,
                    stroke_width=1.5,
                    fill_color="#172943",
                    fill_opacity=1,
                )
            )
        cols, rows = (6, 2) if card.kind == "input" else (5, 4)
        for x in range(cols):
            for y in range(rows):
                r, c = (x, y) if card.kind == "permute" else (y, x)
                brightness = 0.27 + 0.7 * ((c * 7 + r * 5 + c * r) % 13) / 12
                art.add(
                    plate(
                        (x + 0.07) / cols,
                        (y + 0.07) / rows,
                        0.86 / cols,
                        0.86 / rows,
                        color=color,
                        stroke_width=0,
                        fill_opacity=brightness,
                    )
                )
        return art.center()

    def node(self, card: Card, color: str, size: float, point):
        m = self.m
        art = self.tensor(card, color)
        art.scale_to_fit_height(0.96 if card.kind not in {"add", "matmul"} else 0.72)
        title = self.text(_caption([card]), 16.5, 2.45, bold=True)
        dims = self.text(_dimensions(card), 14, 2.42, color, mono=True)
        title.move_to(m.DOWN * 0.69)
        dims.move_to(m.DOWN * 0.98)
        return m.VGroup(art, title, dims).scale(size, about_point=m.ORIGIN).shift(point)

    def wire(self, start, end, color):
        m = self.m
        curve = m.VMobject(stroke_width=2.2, stroke_color=color)
        dx = (end[0] - start[0]) * 0.52 * m.RIGHT
        curve.start_new_path(start)
        curve.add_cubic_bezier_curve_to(start + dx, end - dx, end)
        arrow = m.Polygon(
            end,
            end + 0.12 * m.LEFT + 0.06 * m.UP,
            end + 0.12 * m.LEFT + 0.06 * m.DOWN,
            stroke_width=0,
            fill_color=color,
            fill_opacity=1,
        )
        return m.VGroup(curve, arrow)

    def header(self):
        m = self.m
        title = self.text(self.view.title, 33, 9.5, bold=True)
        title.move_to(6.56 * m.LEFT + 3.19 * m.UP, aligned_edge=m.LEFT)
        sub = self.text(self.view.subtitle.upper(), 13, 9.5, _MINT, True, True)
        sub.move_to(6.56 * m.LEFT + 3.68 * m.UP, aligned_edge=m.LEFT)
        lines = [
            m.Line([-6.56, y, 0], [6.56, y, 0], color="#29405F", stroke_width=1.25)
            for y in (2.68, -2.85)
        ]
        track = m.Line([3.95, 3.1, 0], [6.56, 3.1, 0], stroke_width=3, color="#29405F")
        return m.VGroup(title, sub, track, *lines)

    def readout(self, stage: int, names: list[str]):
        m = self.m
        cards = [self.view.cards[k] for k in names]
        counter = self.text(f"STAGE   {stage + 1:02} / {self.total:02}", 15, 2.6, _MINT, True, True)
        counter.move_to([6.56, 3.46, 0], aligned_edge=m.RIGHT)
        progress = m.Line(
            [3.95, 3.1, 0],
            [3.95 + 2.61 * (stage + 1) / self.total, 3.1, 0],
            color=_MINT,
            stroke_width=3,
        )
        label = self.text(_caption(cards), 21, 7.1, bold=True)
        label.move_to([-6.56, -3.4, 0], aligned_edge=m.LEFT)

        def signature(card):
            inputs = [_dimensions(self.view.cards[k]) for k in card.inputs]
            return (",   ".join(inputs) + "   →   " if inputs else "") + _dimensions(card)

        shapes = "    /    ".join(dict.fromkeys(map(signature, cards)))
        dims = self.text(shapes, 17, 5.65, _MINT, mono=True)
        dims.move_to([6.56, -3.4, 0], aligned_edge=m.RIGHT)
        return m.VGroup(counter, progress, label, dims)

    def shot(self, stages: range):
        m = self.m
        points, colors, nodes, links, ranks = {}, {}, {}, {}, {}
        scale = min(1.0, 2.78 / max(len(self.grid.rows[i]) for i in stages))
        pitch = min(3.92, 11.08 / max(1, len(stages) - 1))
        for i in stages:
            row = self.grid.rows[i]
            x = (i - (stages.start + stages.stop - 1) / 2) * pitch
            nodes[i], links[i] = m.VGroup(), m.VGroup()
            for j, key in enumerate(row):
                y = 0.13 + ((len(row) - 1) / 2 - j) * min(2.65, 5.46 / len(row))
                ranks[key] = i
                p = points[key] = x * m.RIGHT + y * m.UP
                if key in self.view.cards or i == stages.start:
                    origin = self.source.get(key, key)
                    card = self.view.cards[origin]
                    color = self.colors[origin]
                    colors[key] = color
                    nodes[i].add(self.node(card, color, scale, p))
        incoming = {}
        for key in colors:
            if key not in self.view.cards or ranks[key] == stages.start:
                continue
            sources = self.view.cards[key].inputs
            order = sorted(sources, key=lambda src: -points[self.grid.routes[src, key][-2]][1])
            for j, src in enumerate(order):
                incoming[src, key] = (len(order) - 1 - 2 * j) * min(0.105, 0.35 / len(order))
        for (src, dst), route in self.grid.routes.items():
            for a, b in pairwise(route):
                if a not in points or b not in points:
                    continue
                start = points[a] + (0.7 * scale * m.RIGHT if a in colors else 0)
                end = points[b] - (0.7 * scale * m.RIGHT if b in colors else 0)
                if b == dst:
                    end += incoming[src, dst] * scale * m.UP
                stage = ranks[b]
                links[stage].add(self.wire(start, end, colors.get(b, self.colors[src])))
        return nodes, links

    def play(self, scene):
        m = self.m
        scene.add(self.header())
        previous = None
        for stages in _pages(self.total):
            nodes, links = self.shot(stages)
            content = m.VGroup(*links.values(), *nodes.values())
            ghost = content.copy().fade(0.67)
            scene.add(ghost)
            for i in stages:
                if i == stages.start and i:
                    scene.add(nodes[i])
                    continue
                names = [k for k in self.grid.rows[i] if k in self.view.cards]
                caption = self.readout(i, names)
                changes = [m.FadeIn(nodes[i])]
                if previous is not None:
                    scene.remove(previous)
                scene.add(caption)
                pulses = []
                for wire in links[i]:
                    pulse = m.VGroup(
                        m.Dot(radius=0.12, color=_MINT, fill_opacity=0.19),
                        m.Dot(radius=0.045, color=_INK),
                    )
                    pulses.append(pulse)
                    changes.extend([m.Create(wire), m.MoveAlongPath(pulse, wire[0])])
                scene.play(*changes, run_time=0.8)
                scene.remove(*pulses)
                scene.wait(0.5)
                previous = caption
            if stages.stop < self.total:
                scene.wait(0.55)
                scene.remove(ghost)
                scene.play(m.FadeOut(content, shift=m.LEFT * 0.55), run_time=0.42)
        scene.wait(1.6)


def render_movie(
    graph: Analysis | Architecture | dict,
    output: Path,
    *,
    depth: int | None = 0,
    focus: str | None = None,
) -> Path:
    """Animate a block projection as a 1280 × 720, 24 fps MP4."""
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise ValueError("choose a .mp4 output for Manim")
    view = project(graph if isinstance(graph, Analysis) else analyze(graph), depth, focus)
    try:
        import manim as m
    except ImportError as exc:
        raise ValueError(
            "MP4 rendering requires Manim. Run python -m pip install -e '.[motion]' "
            "from the project root."
        ) from exc

    class ArchitectureScene(m.Scene):
        def construct(self):
            _Film(m, view).play(self)

    with _LOCK, TemporaryDirectory(prefix="archmaster-") as temp:
        options = {
            "renderer": "cairo",
            "media_dir": temp,
            "format": "mp4",
            "output_file": "diagram",
            "pixel_width": 1280,
            "pixel_height": 720,
            "frame_rate": 24,
            "background_color": _BG,
            "frame_width": 128 / 9,
            "frame_height": 8,
            "verbosity": "ERROR",
            "progress_bar": "none",
            "disable_caching": True,
            "write_to_movie": True,
            "save_last_frame": False,
            "preview": False,
        }
        with m.tempconfig(options):
            scene = ArchitectureScene()
            scene.render()
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(scene.renderer.file_writer.movie_file_path, output)
    return output
