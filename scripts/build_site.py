"""Generate the static project gallery. Run python scripts/build_site.py after installation."""

import json
import re
import shutil
import tempfile
from html import escape
from pathlib import Path
from string import Template

from architecture_master import analyze, build_model
from architecture_master.view import layout, project

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
EXAMPLES = ROOT / "examples"
BUILD = ROOT / "build"
DEST = BUILD / "site"

# Fixed publication list. No repository scans, credentials, weights or user-generated files.
MODELS = [
    ("mnist", "MNIST", "Vision", "Follow a digit from 28 × 28 pixels to 10 scores."),
    ("transformer", "Transformer", "Language", "See how the decoder attends to the encoder."),
    ("deepseek", "DeepSeek-V3", "Language", "Look inside the attention and expert layers."),
    ("resnet", "ResNet-34", "Vision", "Compare both paths through a residual block."),
    ("vit", "Vision Transformer", "Vision", "See why 196 image patches become 197 tokens."),
    ("bert", "BERT-base", "Language", "Trace the three inputs to a token embedding."),
    ("unet", "U-Net", "Vision", "Follow the skip connections across the U."),
    ("moe", "Sparse MoE", "Routing", "Route each token to four of the 32 experts."),
    ("gcn", "GCN", "Graphs", "Follow one citation network through two layers."),
    ("mamba", "Mamba", "Language", "Track the state and gate through the mixer."),
]
ASSETS = ("launch.mp4", "launch-poster.png", "social.png")
BUNDLE = {"index.html", "overview.svg", "pipeline.svg", "volumes.svg", "model.json", "report.json"}


def thumbnail(model, slug):
    """Draw a small, unlabelled projection using the explorer's real routes."""
    depth = 1 if slug in {"vit", "mamba", "bert"} else 0
    view = project(model, depth)
    grid = layout(view.cards)
    step = 298 / max(1, len(grid.rows) - 1)
    pitch = min(62, 108 / max(1, max(map(len, grid.rows)) - 1))
    pos = {
        key: (round(31 + i * step), round(80 + (j - (len(row) - 1) / 2) * pitch))
        for i, row in enumerate(grid.rows)
        for j, key in enumerate(row)
    }
    parts = ['<svg viewBox="0 0 360 160" aria-hidden="true" fill="none">']
    for route in grid.routes.values():
        x, y = pos[route[0]]
        d = f"M{x} {y}"
        for node in route[1:]:
            a, b = pos[node]
            m = (a + x) / 2
            d += f"C{m} {y} {m} {b} {a} {b}"
            x, y = a, b
        parts.append(f'<path class="wire" d="{d}"/>')
    size = min(1.0, step / 44, pitch / 46)
    for key, card in view.cards.items():
        x, y = pos[key]
        kind = "out" if key in view.outputs else "in" if not card.inputs else "mid"
        parts.append(f'<g class="{kind}" transform="translate({x} {y}) scale({size:.2f})">')
        if card.kind in {"relu", "add", "gelu", "layer_norm", "sigmoid"}:
            parts.append('<circle r="9"/><circle r="4" fill="currentColor"/>')
        else:
            slices = 3 if card.repeat > 1 or len(card.shapes[0]) > 3 else 1
            for i in range(slices):
                dx = (slices - 1) * 3 - i * 6
                parts.append(
                    f'<g transform="translate({dx} 0) skewY(21)">'
                    '<rect x="-10" y="-19" width="20" height="38" rx="3"/>'
                    '<path d="M-5 -14V14M0 -14V14M5 -14V14" opacity=".55"/></g>'
                )
        parts.append("</g>")
    return "".join([*parts, "</svg>"])


def explorer(page, title):
    html = page.read_text(encoding="utf-8")
    # Keep the exported viewer standalone, including its original content security policy.
    anchor = '<div class="brand">'
    if html.count(anchor) != 1:
        raise ValueError("Check the gallery link against the updated explorer template.")
    html = html.replace(
        anchor,
        '<a href="../#gallery" style="color:#3751cd;white-space:nowrap;'
        'font-weight:600;text-decoration:none">← Gallery</a>' + anchor,
    ).replace(
        "<title>Architecture Master</title>",
        f"<title>{escape(title)} · Architecture Master</title>",
    )
    page.write_text(html, encoding="utf-8")


def card(folder, slug, name, category, description):
    source_dir = EXAMPLES if slug in {"resnet", "transformer"} else EXAMPLES / "gallery"
    source = source_dir / (slug + (".arch" if slug == "deepseek" else ".json"))
    bundle = folder / slug
    manifest = build_model(source, bundle)
    if {p.name for p in bundle.iterdir()} - BUNDLE:
        raise ValueError(f"Unexpected build artifacts in {slug}.")
    model = analyze(json.loads((bundle / "model.json").read_text(encoding="utf-8")))
    explorer(bundle / "index.html", name)
    links = [("pipeline.svg", "Pipeline SVG", "pipeline.svg"), ("model.json", "JSON", "json")]
    if "volumes.svg" in manifest["files"]:
        links.append(("volumes.svg", "3D SVG", "volumes.svg"))
    if slug in {"mnist", "deepseek"}:
        filename = f"{slug}.arch"
        shutil.copyfile(source_dir / filename, bundle / filename)
        links.append((filename, ".arch", "arch"))
    downloads = "".join(
        f'<a href="{slug}/{file}" download="{slug}.{suffix}" '
        f'aria-label="Download {name} {label}">{label}</a>'
        for file, label, suffix in links
    )
    search = " ".join(
        [
            slug,
            model.graph.name,
            *sorted({n.op for n in model.nodes.values()}),
            *(n.label for n in model.nodes.values() if n.label),
            *(b.label for b in model.graph.blocks.values()),
        ]
    )
    return f"""
    <article id="{slug}" data-category="{category}" data-search="{escape(search)}" data-model="{slug}">
      <a class="open" href="{slug}/">
        <div class="preview">{thumbnail(model, slug)}</div>
        <div class="meta">{category} <span>{len(model.nodes)} nodes</span></div>
        <h3>{name}<span aria-hidden="true">↗</span></h3>
        <p>{description}</p>
      </a>
      <div class="downloads">{downloads}</div>
    </article>"""


def render(folder):
    assets = folder / "assets"
    assets.mkdir()
    for filename in ASSETS:
        shutil.copyfile(ROOT / "docs" / "assets" / filename, assets / filename)
    shutil.copyfile(ROOT / "docs" / "pytorch-license.txt", folder / "pytorch-license.txt")
    for filename in ("app.js", "style.css", "mark.svg"):
        shutil.copyfile(SITE / filename, folder / filename)
    cards = [card(folder, *spec) for spec in MODELS]
    mnist = folder / "mnist"
    graph = json.loads((mnist / "model.json").read_text(encoding="utf-8"))
    report = json.loads((mnist / "report.json").read_text(encoding="utf-8"))
    steps = [
        {
            "label": node.get("label", "Input"),
            "shape": report["shapes"][node["id"]],
            "line": int(re.search(r"main\.py:(\d+)", node["evidence"])[1]),
        }
        for node in graph["nodes"]
    ]
    template = Template((SITE / "index.html").read_text(encoding="utf-8"))
    html = template.substitute(
        count=len(cards), cards="".join(cards), steps=json.dumps(steps).replace("<", r"\u003c")
    )
    (folder / "index.html").write_text(html, encoding="utf-8")
    (folder / ".nojekyll").touch()


def main():
    BUILD.mkdir(exist_ok=True)
    if BUILD.is_symlink() or DEST.is_symlink():
        raise FileExistsError("Use a local build/site directory without symlinks.")
    if DEST.exists() and any(DEST.iterdir()):
        page = DEST / "index.html"
        if (
            not (DEST / ".nojekyll").is_file()
            or not page.is_file()
            or '<meta name="generator" content="Architecture Master">'
            not in page.read_text(encoding="utf-8")
        ):
            raise FileExistsError("Use an empty build/site or a previous Architecture Master site.")
    # Stage a fresh allowlisted tree. A missing input leaves the last successful build intact.
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        stage = Path(temp) / "site"
        stage.mkdir()
        render(stage)
        if DEST.exists():
            DEST.rename(Path(temp) / "previous")
        stage.rename(DEST)
    print(f"Built {len(MODELS)} interactive examples in build/site/")


if __name__ == "__main__":
    main()
