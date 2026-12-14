"""Project nested blocks onto a smaller graph, then route edges through empty lanes."""

import itertools
from collections import defaultdict
from dataclasses import dataclass

from .graph import Analysis, order
from .shapes import Tensor, require


@dataclass
class Card:
    label: str
    kind: str
    shapes: list[Tensor]
    inputs: list[str]
    context: str = ""
    repeat: int = 1
    details: str = ""


@dataclass
class View:
    title: str
    subtitle: str
    cards: dict[str, Card]
    outputs: set[str]


def project(a: Analysis, depth: int | None = 0, focus: str | None = None) -> View:
    """Depth is relative to focus. None expands every block."""
    require(depth is None or depth >= 0, "depth must be non-negative or all")
    require(focus is None or focus in a.members, f"unknown block {focus}")
    blocks = a.graph.blocks
    prefix = focus + "/" if focus else ""
    visible = a.members[focus] if focus else set(a.nodes)
    endpoints = a.exits[focus] if focus else a.outputs
    cards: dict[str, Card] = {}
    owners = {}

    def caption(path):
        block = blocks[path]
        return block.label + (f" ×{block.repeat}" if block.repeat > 1 else "")

    title = a.graph.name
    subtitle = "Overview" if depth == 0 and blocks else "Operations"
    if focus:
        title = caption(focus)
        subtitle = "   /   ".join(
            [a.graph.name, *[caption(b) for b in sorted(blocks) if focus.startswith(b + "/")]]
        )

    for node in a.nodes.values():
        if node.id not in visible:
            continue
        path = node.block or ""
        parts = path.removeprefix(prefix).split("/") if path and path != focus else []
        collapsed = depth is not None and len(parts) > depth
        group = prefix + "/".join(parts[: depth + 1]) if collapsed else None
        owner = "block:" + group if group else node.id
        owners[node.id] = owner
        if owner in cards:
            continue
        parent = group.rpartition("/")[0] if group else path
        context = ""
        if parent and parent != focus:
            context = " / ".join(
                caption(b)
                for b in sorted(blocks)
                if b.startswith(prefix) and (b == parent or parent.startswith(b + "/"))
            )
        if group:
            block = blocks[group]
            cards[owner] = Card(
                block.label,
                "block",
                [a.shapes[i] for i in a.exits[group]],
                [],
                context,
                block.repeat,
                group,
            )
        else:
            label = node.label or (
                node.id if node.op == "input" else node.op.replace("_", " ").capitalize()
            )
            details = " · ".join(
                filter(
                    None, [node.id, node.op, str(node.params) if node.params else "", node.evidence]
                )
            )
            cards[owner] = Card(label, node.op, [a.shapes[node.id]], [], context, details=details)

    for node in a.nodes.values():
        if node.id not in visible:
            continue
        target = owners[node.id]
        for src in node.inputs:
            if src not in owners:
                # A cut edge becomes a labeled input to the selected block.
                source = a.nodes[src]
                label = source.label or src
                for path in sorted(blocks):
                    if src in a.exits[path] and not focus.startswith(path + "/"):
                        label = caption(path)
                        break
                owners[src] = src
                cards[src] = Card(label, "input", [a.shapes[src]], [], "From outside", details=src)
            origin = owners[src]
            if origin != target and origin not in cards[target].inputs:
                cards[target].inputs.append(origin)
    return View(title, subtitle, cards, {owners[k] for k in endpoints})


@dataclass
class Layout:
    rows: list[list[str]]
    routes: dict[tuple[str, str], list[str]]


def layout(cards: dict[str, Card]) -> Layout:
    """Layer a DAG, inserting one waypoint per skipped row on residual connections."""
    deps = {key: c.inputs for key, c in cards.items()}
    keys = order(deps)
    rank = {}
    for key in keys:
        rank[key] = max((rank[p] + 1 for p in deps[key]), default=0)

    rows = [[] for _ in range(max(rank.values()) + 1)]
    parents = defaultdict(list)
    children = defaultdict(list)
    routes = {}
    for key in cards:
        rows[rank[key]].append(key)
    for target, sources in deps.items():
        for src in sources:
            route = [src]
            for i in range(rank[src] + 1, rank[target]):
                waypoint = f"@{len(routes)}.{i}"
                rows[i].append(waypoint)
                route.append(waypoint)
            route.append(target)
            routes[src, target] = route
            for u, v in itertools.pairwise(route):
                parents[v].append(u)
                children[u].append(v)
    # Stable barycenter sweeps keep forked paths together. Ties retain source order.
    pos = {k: i for row in rows for i, k in enumerate(row)}
    for _ in range(3):
        for layers, neighbors in [(rows[1:], parents), (rows[-2::-1], children)]:
            for row in layers:

                def center(key, neighbors=neighbors):
                    links = neighbors[key]
                    return sum(pos[p] for p in links) / len(links) if links else pos[key]

                row.sort(key=center)
                pos.update({k: i for i, k in enumerate(row)})
    return Layout(rows, routes)
