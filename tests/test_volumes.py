import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master import analyze, import_sequential
from architecture_master.render import to_png
from architecture_master.view import project
from architecture_master.volumes import render_volumes


def resnet():
    return analyze(json.loads(Path("examples/resnet.json").read_text()))


@pytest.mark.parametrize("options", [{}, {"depth": 1}, {"focus": "conv4"}, {"focus": "classifier"}])
def test_volume_projection_keeps_shapes_and_edges(options):
    graph = resnet()
    svg = render_volumes(graph, **options)
    assert svg == render_volumes(graph.graph, **options)
    view = project(graph, **options)
    root = ElementTree.fromstring(svg)
    assert int(root.attrib["width"]) > int(root.attrib["height"])
    assert not any(e.tag.endswith(("image", "script", "foreignObject")) for e in root.iter())
    assert {e.get("data-node"): e.get("data-shape") for e in root.findall(".//*[@data-node]")} == {
        key: " × ".join(map(str, c.shapes[0])) for key, c in view.cards.items()
    }
    assert {(e.get("data-from"), e.get("data-to")) for e in root.findall(".//*[@data-from]")} == {
        (parent, key) for key, c in view.cards.items() for parent in c.inputs
    }


def test_classifier_png_and_unordered_nodes():
    graph = import_sequential(Path("examples/classifier.py").read_text(), ["B", 3, 32, 32])
    graph["nodes"].reverse()
    svg = render_volumes(graph)
    assert svg.index('data-node="x"') < svg.index('data-node="linear_6"')
    assert "B × 16 × 4 × 4" in svg and "B × 256" in svg and "B × 10" in svg
    assert to_png(svg).startswith(b"\x89PNG")


def test_no_silent_loss_of_branches_or_sequence_axes():
    with pytest.raises(ValueError, match="one chain"):
        render_volumes(resnet(), focus="conv3/transition")
    with pytest.raises(ValueError, match="feature maps"):
        render_volumes(
            {"name": "Sequence", "nodes": [{"id": "x", "op": "input", "shape": ["B", "T", 512]}]}
        )


def test_symbolic_dimensions_escaped_text_and_bounded_detail():
    graph = {
        "name": "A&B",
        "nodes": [
            {
                "id": "x",
                "op": "input",
                "shape": ["B", 10**12, "H", "W"],
                "label": "</text><script>1</script>",
            }
        ],
    }
    svg = render_volumes(graph)
    ElementTree.fromstring(svg)
    assert "<script>" not in svg
    assert "B × 1000000000000 × H × W" in svg
    assert len(svg) < 15_000
