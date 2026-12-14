"""Compile one DAG before constructing any of its visible projections."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from .model import Architecture, Node
from .shapes import Tensor, infer, require


@dataclass
class Analysis:
    graph: Architecture
    nodes: dict[str, Node]
    shapes: dict[str, Tensor]
    outputs: list[str]
    members: dict[str, set[str]]
    exits: dict[str, list[str]]

    def report(self) -> dict:
        return {
            "name": self.graph.name,
            "outputs": self.outputs,
            "shapes": self.shapes,
            "blocks": self.exits,
            "unchecked": [n.id for n in self.nodes.values() if n.op == "custom"],
        }


def order(dependencies: dict[str, list[str]]) -> list[str]:
    try:
        return list(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError(f"cycle through {' -> '.join(exc.args[1])}") from None


def _check_block_order(graph: Architecture) -> None:
    """A path may not leave a collapsed block and then re-enter it.

    Check every cut of the hierarchy. Validating blocks one at a time misses
    cycles formed only by contracting two sibling blocks simultaneously.
    """
    paths = {node.id: node.block.split("/") if node.block else [] for node in graph.nodes}
    for depth in range(max(map(len, paths.values()))):
        owners = {
            key: "block:" + "/".join(path[: depth + 1]) if len(path) > depth else key
            for key, path in paths.items()
        }
        deps = {key: [] for key in owners.values()}
        for node in graph.nodes:
            target = owners[node.id]
            deps[target].extend(owners[p] for p in node.inputs if owners[p] != target)
        try:
            order(deps)
        except ValueError as exc:
            raise ValueError(
                f"collapsing blocks at depth {depth} creates a {exc}. Split the interleaved blocks."
            ) from exc


def analyze(graph: Architecture | dict) -> Analysis:
    """Check graph structure, infer every tensor and verify repeated block boundaries."""
    if not isinstance(graph, Architecture):
        graph = Architecture.model_validate(graph)
    nodes = {}
    consumers = {n.id: set() for n in graph.nodes}
    members = {b: set() for b in graph.blocks}
    for node in graph.nodes:
        require(node.id not in nodes, f"duplicate id {node.id}")
        nodes[node.id] = node
        for parent in node.inputs:
            require(parent in consumers, f"{node.id}: unknown input {parent}")
            consumers[parent].add(node.id)
        path = node.block
        while path:
            require(path in members, f"{node.id}: undeclared block {path}")
            members[path].add(node.id)
            path = path.rpartition("/")[0]

    shapes = {}
    for key in order({n.id: n.inputs for n in graph.nodes}):
        node = nodes[key]
        try:
            shape = infer(node, [shapes[i] for i in node.inputs])
            require(1 <= len(shape) <= 16, "rank must be between 1 and 16")
            if node.shape is not None:
                require(tuple(node.shape) == shape, f"asserted {node.shape}, inferred {shape}")
            shapes[key] = shape
        except ValueError as exc:
            note = f" ({node.evidence})" if node.evidence else ""
            raise ValueError(f"{key}: {exc}{note}") from exc

    outputs = [key for key, users in consumers.items() if not users]
    exits = {}
    for path, block in graph.blocks.items():
        ids = members[path]
        require(bool(ids), f"empty block {path}")
        exits[path] = [k for k in nodes if k in ids and (k in outputs or consumers[k] - ids)]
        if block.repeat == 1:
            require(block.state is None, f"{path}: state only applies to repeated blocks")
            continue
        incoming = [i for n in graph.nodes if n.id in ids for i in n.inputs if i not in ids]
        require(
            bool(incoming) and len(exits[path]) == 1, f"{path}: repeat needs an input and one exit"
        )
        state = block.state or incoming[0]
        require(state in incoming, f"{path}: {state} is not an external input")
        require(
            shapes[state] == shapes[exits[path][0]],
            f"{path}: repeat must preserve shape of {state}",
        )
    _check_block_order(graph)
    return Analysis(graph, nodes, shapes, outputs, members, exits)
