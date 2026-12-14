"""Portable HTML explorer. Compute projections in Python so the browser only displays them."""

import json
from dataclasses import asdict
from importlib.resources import files

from .graph import Analysis, analyze
from .model import Architecture
from .render import _draw
from .view import layout, project


def render_html(
    graph: Architecture | Analysis | dict, *, depth: int | None = 0, focus: str | None = None
) -> str:
    """Embed the graph and its views in an offline, interactive document."""
    result = graph if isinstance(graph, Analysis) else analyze(graph)
    graph = result.graph
    views = {}
    for path in [None, *graph.blocks]:
        base_depth = len(path.split("/")) if path else 0
        levels = max(
            (
                len(k.split("/")) - base_depth
                for k in graph.blocks
                if not path or k.startswith(path + "/")
            ),
            default=0,
        )
        for level in range(levels + 1):
            view = project(result, level, path)
            key = f"{path or ''}:{level}"
            views[key] = {
                "svg": _draw(view),
                "cards": {k: asdict(c) for k, c in view.cards.items()},
                "rows": [[k for k in row if k in view.cards] for row in layout(view.cards).rows],
                "levels": levels,
            }
    if focus is not None and focus not in graph.blocks:
        raise ValueError(f"unknown block {focus}")
    if depth is not None and depth < 0:
        raise ValueError("depth must be non-negative or all")
    data = {
        "graph": graph.model_dump(exclude_defaults=True),
        "views": views,
        "focus": focus or "",
        "depth": depth,
        "exits": result.exits,
        "shapes": result.shapes,
    }
    # Keep model text in a data-only island. No user string is executable HTML.
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    template = files("architecture_master").joinpath("explorer.html").read_text(encoding="utf-8")
    return template.replace("__PAYLOAD__", payload)
