"""Film the real PyTorch MNIST graph. Install the motion extra and run from the project root.

python scripts/launch_film.py --source tmp/pytorch-examples/mnist/main.py --bundle outputs/mnist
"""

import argparse
import io
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import av
import cairo
import numpy as np
import resvg_py

from architecture_master import analyze

FPS, DURATION = 24, 30
WIDTH, HEIGHT = 1920, 1080
BG, INK, SOFT = "091426", "F2F7FF", "A8BBD3"
MINT, IRIS, GOLD, EDGE = "5CF1CA", "A4ACFF", "FFB184", "2A415E"
SANS, MONO = (
    ("Helvetica Neue", "Menlo") if sys.platform == "darwin" else ("DejaVu Sans", "DejaVu Sans Mono")
)


@lru_cache
def rgb(color):
    return tuple(int(color[i : i + 2], 16) / 255 for i in (0, 2, 4))


def ease(time, start, duration=0.55):
    u = max(0, min(1, (time - start) / duration))
    return u * u * (3 - 2 * u)


def ink(c, color, alpha=1):
    c.set_source_rgba(*rgb(color), alpha)


def text(
    c, x, y, message, size=22, color=INK, *, bold=False, mono=False, align=0, limit=1160, alpha=1
):
    c.save()
    c.select_font_face(
        MONO if mono else SANS,
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    c.set_font_size(size)
    w = c.text_extents(message).x_advance
    if w > limit:
        c.set_font_size(size * limit / w)
        w = limit
    ink(c, color, alpha)
    c.move_to(x - align * w, y)
    c.show_text(message)
    c.restore()


def line(c, a, b, color=EDGE, width=1, alpha=1):
    ink(c, color, alpha)
    c.move_to(*a)
    c.line_to(*b)
    c.set_line_width(width)
    c.stroke()


def face(c, points, color, alpha=1):
    ink(c, color, alpha)
    c.move_to(*points[0])
    for p in points[1:]:
        c.line_to(*p)
    c.close_path()
    c.fill()


def box(c, x, y, w, h, color, alpha=1, r=12):
    c.new_sub_path()
    for i, (cx, cy) in enumerate(
        [(x + w - r, y + r), (x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r)]
    ):
        c.arc(cx, cy, r, (i - 1) * math.pi / 2, i * math.pi / 2)
    c.close_path()
    ink(c, color, alpha)
    c.fill()


def brand(c, t):
    for i in reversed(range(3)):
        y = 36 + i * 8
        face(
            c,
            [(60, y + 9), (78, y), (96, y + 9), (78, y + 18)],
            MINT if i == 0 else "5078AD" if i == 2 else IRIS,
        )
    text(c, 110, 61, "Architecture Master", 24, bold=True)
    text(c, 1220, 58, "PYTORCH EXAMPLES    /    MNIST", 16, SOFT, mono=True, align=1)
    line(c, (60, 86), (1220, 86))
    labels = ["The model", "Source code", "Pipeline", "Tensor shape", "Export"]
    chapters = [0, 3.8, 10.8, 18, 25.2, DURATION]
    for i, (label, start, end) in enumerate(zip(labels, chapters, chapters[1:])):
        x = 60 + i * 235
        line(c, (x, 651), (x + 218, 651), width=2)
        u = max(0, min(1, (t - start) / (end - start)))
        if u:
            line(c, (x, 651), (x + 218 * u, 651), MINT, 2.5)
        active = start <= t < end
        text(c, x, 683, f"0{i + 1}", 16, MINT if active else SOFT, mono=True)
        text(c, x + 33, 683, label, 17, INK if active else SOFT, bold=active)


def tensor(c, cx, cy, t, shape, show_sizes=False):
    """Orthographic projection. Each of the 64 channels has a separate plane."""
    channels, height, width = shape
    pitch = 0.45 + 0.04 * math.sin(t * 0.85)
    theta = 0.68 + 0.12 * math.sin(t * 0.6)
    u = math.cos(theta) * 21
    v = math.sin(theta) * 21

    def point(a, b, z):
        x, y = a - width / 2, b - height / 2
        # The top few planes pull apart, exposing the spatial extent of one channel.
        lift = (z - channels / 2) * 3 + max(0, z - channels + 4) ** 2 * (5 + 0.5 * math.sin(t))
        return cx + x * u - y * v, cy + (x * v + y * u) * pitch - lift + 40

    for layer in range(channels):
        p, q, r, s = (
            point(0, 0, layer),
            point(width, 0, layer),
            point(width, height, layer),
            point(0, height, layer),
        )
        shift = 2.3
        pulse = max(0, 1 - abs(layer - (t * 0.3 % 1) * channels) / 6)
        face(c, [p, q, r, s], "173658")
        for a, b, color in [(q, r, "55E6C6"), (r, s, "8585FA")]:
            face(
                c,
                [a, b, (b[0], b[1] + shift), (a[0], a[1] + shift)],
                color,
                0.35 + 0.38 * layer / channels + 0.25 * pulse,
            )
            line(c, a, b, color, 1, 0.65)
        if layer >= channels - 4:
            for i in range(width):
                for j in range(height):
                    face(
                        c,
                        [
                            point(i + d, j + e, layer)
                            for d, e in [(0, 0), (0.93, 0), (0.93, 0.93), (0, 0.93)]
                        ],
                        MINT if layer == channels - 1 else IRIS,
                        0.47 + 0.41 * math.sin(i * 0.26 + j * 0.5 - t) ** 2,
                    )
    if show_sizes:
        level = channels - 1
        for a, b, count in [
            (point(0, 0, level), point(width, 0, level), width),
            (point(0, 0, level), point(0, height, level), height),
        ]:
            line(c, (a[0], a[1] - 10), (b[0], b[1] - 10), MINT, 1.3)
            text(
                c,
                (a[0] + b[0]) / 2,
                (a[1] + b[1]) / 2 - 19,
                str(count),
                20,
                MINT,
                mono=True,
                align=0.5,
            )
        x = cx + 194
        lo, hi = point(width, 0, 0)[1], point(width, 0, level)[1]
        line(c, (x, lo), (x, hi), IRIS, 1.4)
        for y in (lo, hi):
            line(c, (x - 6, y), (x + 6, y), IRIS, 1.4)
        text(c, x + 14, (lo + hi) / 2 + 7, str(channels), 21, IRIS, mono=True)


class Demo:
    def __init__(self, bundle, source):
        model = analyze(json.loads((bundle / "model.json").read_text(encoding="utf-8")))
        flat = next(n for n in model.nodes.values() if n.op == "flatten")
        self.before = model.shapes[flat.inputs[0]][1:]
        self.width = model.shapes[flat.id][-1]
        if self.before != (64, 12, 12) or self.width != math.prod(self.before):
            raise ValueError("This film requires the PyTorch MNIST 64 × 12 × 12 flatten operation.")
        self.numbers = f"{self.width:,}"
        self.line = int(re.search(r"main.py:(\d+)", flat.evidence).group(1))
        lines = source.read_text(encoding="utf-8").splitlines()
        self.excerpt = lines[self.line - 3 : self.line + 1]
        if "torch.flatten" not in self.excerpt[2]:
            raise ValueError("Source file does not match the saved MNIST evidence.")
        self.keys = list(model.nodes)
        self.shapes = model.shapes
        self.labels = {k: n.label or n.op.title() for k, n in model.nodes.items()}
        self.index = self.keys.index(flat.id)
        self.files = ("index.html", "model.json", "pipeline.svg", "volumes.svg")
        if not all((bundle / name).is_file() for name in self.files):
            raise ValueError("Build the complete MNIST bundle first.")
        pipeline = (bundle / "pipeline.svg").read_text(encoding="utf-8")
        xml = ElementTree.fromstring(pipeline)
        self.x = {}
        for node in xml.findall(".//*[@data-node]"):
            pos = re.findall(r"-?\d+(?:\.\d+)?", node.attrib["transform"])
            self.x[node.attrib["data-node"]] = float(pos[0])
        if set(self.x) != set(self.keys):
            raise ValueError("Expected the expanded MNIST pipeline.svg.")
        self.art = cairo.ImageSurface.create_from_png(
            io.BytesIO(resvg_py.svg_to_bytes(svg_string=pipeline, zoom=2))
        )
        self.volumes = cairo.ImageSurface.create_from_png(
            io.BytesIO(
                resvg_py.svg_to_bytes(
                    svg_string=(bundle / "volumes.svg").read_text(encoding="utf-8"), zoom=1.5
                )
            )
        )

    def intro(self, c, t):
        text(c, 66, 182, "A PYTORCH MODEL WALKTHROUGH", 17, MINT, mono=True, bold=True)
        offset = 18 * (1 - ease(t, 0))
        text(c, 62, 282 + offset, "Why does this", 69, bold=True)
        text(c, 62, 362 + offset, "layer expect", 69, bold=True)
        text(c, 62, 451 + offset, self.numbers + " features?", 70, MINT, bold=True, limit=650)
        text(
            c, 66, 533, "Trace a handwritten digit classifier from source code", 25, SOFT, limit=640
        )
        text(c, 66, 568, "to individual tensor dimensions.", 25, SOFT)
        tensor(c, 940, 362, t, self.before)

    def code(self, c, t):
        text(c, 60, 159, "Read the model directly from the project.", 46, bold=True)
        text(
            c,
            62,
            203,
            "The agent finds Net and traces its forward pass without running the code.",
            24,
            SOFT,
        )
        box(c, 60, 239, 1160, 226, "101F36")
        text(c, 87, 275, "pytorch/examples   /   mnist/main.py", 18, MINT, mono=True)
        line(c, (86, 291), (1194, 291))
        box(c, 77, 374, 1126, 36, "193A49", ease(t, 0.25))
        for i, code in enumerate(self.excerpt):
            y = 328 + i * 36
            text(c, 118, y, str(self.line + i - 2), 19, SOFT, mono=True, align=1)
            text(c, 148, y, code.strip(), 24, MINT if i == 2 else INK, bold=i == 2, mono=True)
        text(c, 1178, 399, "FLATTEN", 17, MINT, bold=True, mono=True, align=1, alpha=ease(t, 0.45))
        for i, command in enumerate(
            [
                "archmaster scan mnist",
                "archmaster project --entry mnist/main.py:Net --shape B,1,28,28 -o outputs/mnist",
            ]
        ):
            progress = ease(t, 0.8 + 1.15 * i, 0.85 + i * 0.95)
            if progress:
                text(c, 69, 526 + 51 * i, "$", 23, MINT, mono=True)
                text(
                    c,
                    102,
                    526 + 51 * i,
                    command[: round(len(command) * progress)],
                    22,
                    INK,
                    mono=True,
                    limit=1090,
                )

    def pipeline(self, c, t):
        text(c, 60, 160, "Follow the forward pass.", 48, bold=True)
        text(
            c,
            62,
            207,
            f"{len(self.keys)} tensors checked   /   outputs/mnist/pipeline.svg",
            20,
            MINT,
            mono=True,
        )
        u = ease(t, 0.55, 4.7)
        focus = (self.index - 0.1) * u
        x = 230 + (640 - 230) * u
        center = self.x[self.keys[0]] + (self.x[self.keys[1]] - self.x[self.keys[0]]) * focus
        c.save()
        c.rectangle(0, 236, 1280, 302)
        c.clip()
        c.translate(x - center * 1.35, 236 - 88 * 1.35)
        c.scale(0.675, 0.675)
        c.set_source_surface(self.art)
        c.paint()
        c.restore()
        for start, end in ((0, 130), (1280, 1150)):
            shade = cairo.LinearGradient(start, 0, end, 0)
            shade.add_color_stop_rgba(0, *rgb(BG), 1)
            shade.add_color_stop_rgba(1, *rgb(BG), 0)
            c.rectangle(min(start, end), 236, 130, 302)
            c.set_source(shade)
            c.fill()
        key = self.keys[round(focus)]
        pos = x + (self.x[key] - center) * 1.35
        line(c, (pos - 120, 518), (pos + 120, 518), MINT, 3)
        text(c, 64, 589, self.labels[key], 30, bold=True, limit=560)
        text(c, 1214, 589, " × ".join(map(str, self.shapes[key])), 30, MINT, mono=True, align=1)
        if t >= 5.2:
            text(
                c,
                642,
                590,
                f"mnist/main.py  ·  line {self.line}",
                18,
                SOFT,
                mono=True,
                align=0.5,
                alpha=ease(t, 5.2),
            )

    def shape(self, c, t):
        tensor(c, 307, 374, t, self.before, True)
        text(c, 616, 182, "TORCH.FLATTEN    /    DIMENSION 1", 17, MINT, bold=True, mono=True)
        text(c, 612, 253, "One row per image.", 48, bold=True)
        text(c, 616, 311, "64 channels, each with a 12 × 12 grid.", 25, SOFT)
        text(c, 614, 403, "64 × 12 × 12", 49, IRIS, bold=True, mono=True)
        text(c, 614, 488, "= " + self.numbers, 68, MINT, bold=True, mono=True, alpha=ease(t, 1.5))
        text(c, 616, 553, "The batch dimension stays unchanged.", 24, SOFT, alpha=ease(t, 2.55))
        text(c, 616, 598, "B × 9,216", 25, INK, bold=True, mono=True, alpha=ease(t, 3.05))

    def export(self, c, t):
        text(c, 60, 164, "Explore it. Export it. Review the code.", 49, bold=True)
        text(c, 62, 210, "The same graph drives every view.", 25, SOFT)
        c.save()
        box(c, 60, 250, 1160, 222, "FFFFFF")
        scale = 1150 / self.volumes.get_width()
        c.translate(65, 361 - self.volumes.get_height() * scale / 2)
        c.scale(scale, scale)
        c.set_source_surface(self.volumes)
        c.paint()
        c.restore()
        for i, file in enumerate(self.files):
            text(
                c, 200 + i * 292, 515, file, 19, SOFT, mono=True, align=0.5, alpha=ease(t, i * 0.15)
            )
        text(
            c,
            640,
            603,
            "github.com/Ana7ol/architecture_Master",
            31,
            MINT,
            bold=True,
            mono=True,
            align=0.5,
        )

    def frame(self, t):
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
        c = cairo.Context(surface)
        c.scale(WIDTH / 1280, HEIGHT / 720)
        ink(c, BG)
        c.paint()
        brand(c, t)
        chapters = [
            (0, self.intro),
            (3.8, self.code),
            (10.8, self.pipeline),
            (18, self.shape),
            (25.2, self.export),
        ]
        for i, (start, draw) in enumerate(chapters):
            end = chapters[i + 1][0] if i + 1 < len(chapters) else 31
            if start <= t < end:
                alpha = (ease(t, start, 0.25) if start else 1) * (1 - ease(t, end - 0.25, 0.25))
                c.save()
                if alpha < 1:
                    c.push_group()
                    c.translate(0, (1 - alpha) * (15 if t < end - 0.25 else -15))
                draw(c, t - start)
                if alpha < 1:
                    c.pop_group_to_source()
                    c.paint_with_alpha(alpha)
                c.restore()
        surface.flush()
        return surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("outputs/mnist"))
    parser.add_argument("--source", type=Path, default=Path("tmp/pytorch-examples/mnist/main.py"))
    parser.add_argument("--movie", type=Path, default=Path("outputs/launch.mp4"))
    parser.add_argument("--poster", type=Path, default=Path("outputs/launch-poster.png"))
    args = parser.parse_args()
    demo = Demo(args.bundle, args.source)
    args.poster.parent.mkdir(exist_ok=True, parents=True)
    demo.frame(1.7).write_to_png(str(args.poster))
    args.movie.parent.mkdir(exist_ok=True, parents=True)
    with av.open(str(args.movie), "w", options={"movflags": "+faststart"}) as encoder:
        stream = encoder.add_stream(
            "libx264", rate=FPS, options={"crf": "17", "preset": "veryfast"}
        )
        stream.codec_context.width, stream.codec_context.height = WIDTH, HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for frame_num in range(FPS * DURATION):
            image = demo.frame(frame_num / FPS)
            pixels = np.frombuffer(image.get_data(), dtype=np.uint8).reshape((HEIGHT, WIDTH, 4))
            frame = av.VideoFrame.from_ndarray(pixels, format="bgra")
            encoder.mux(stream.encode(frame))
        encoder.mux(stream.encode())


if __name__ == "__main__":
    main()
