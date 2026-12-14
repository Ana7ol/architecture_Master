import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master import analyze
from architecture_master.pipeline import render_pipeline
from architecture_master.render import to_png
from architecture_master.view import project


@pytest.mark.parametrize(
    "name,focus",
    [
        ("transformer", None),
        ("transformer", "decoder"),
        ("transformer", "decoder/cross"),
        ("resnet", "conv3/transition"),
    ],
)
def test_pipeline_preserves_projection(name, focus):
    analysis = analyze(json.loads(Path(f"examples/{name}.json").read_bytes()))
    view = project(analysis, focus=focus)
    svg = render_pipeline(analysis, focus=focus)
    assert svg == render_pipeline(analysis.graph, focus=focus)
    root = ElementTree.fromstring(svg)
    assert int(root.attrib["width"]) > int(root.attrib["height"])
    assert not any(e.tag.endswith(("image", "script", "foreignObject")) for e in root.iter())
    nodes = {e.get("data-node"): e for e in root.findall(".//*[@data-node]")}
    assert nodes.keys() == view.cards.keys()
    for key, c in view.cards.items():
        for shape in c.shapes:
            assert " × ".join(map(str, shape)) in nodes[key].itertext()
    assert {(e.get("data-from"), e.get("data-to")) for e in root.findall(".//*[@data-from]")} == {
        (parent, key) for key, c in view.cards.items() for parent in c.inputs
    }


def test_pipeline_png_and_escaped_labels():
    graph = {
        "name": "CNN & MLP",
        "nodes": [{"id": "x", "op": "input", "shape": ["B", 8], "label": "<script>"}],
    }
    svg = render_pipeline(graph)
    assert "CNN &amp; MLP" in svg and "<script>" not in svg
    assert to_png(svg).startswith(b"\x89PNG")
