import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master import analyze, render_html, render_pipeline


def load_graph(name):
    return json.loads(Path(f"examples/gallery/{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name,output,unchecked",
    [
        ("gcn", (2708, 7), set()),
        ("moe", ("B", "T", 512), {"indices", "selected", "dispatch"}),
        ("mamba", ("B", "L", 1024), {"local", "delta", "scan"}),
    ],
)
def test_gallery_views_and_evidence(name, output, unchecked):
    model = analyze(load_graph(name))
    (sink,) = model.outputs
    assert model.shapes[sink] == output
    assert set(model.report()["unchecked"]) == unchecked
    assert all(node.evidence for node in model.graph.nodes)
    html = render_html(model)
    for focus in [None, *model.graph.blocks]:
        if focus:
            assert focus in html
        svg = ElementTree.fromstring(render_pipeline(model, focus=focus))
        assert svg.findall(".//*[@data-node]")
        assert not svg.findall(".//{*}image")


def test_gcn_uses_the_same_graph_for_both_propagation_steps():
    graph = load_graph("gcn")
    model = analyze(graph)
    assert model.nodes["aggregate"].inputs == ["adjacency", "project"]
    assert model.nodes["scores"].inputs == ["adjacency", "logits"]
    assert model.shapes["aggregate"] == (2708, 16)
    assert model.nodes["topics"].params["dim"] == 1

    adjacency = next(node for node in graph["nodes"] if node["id"] == "adjacency")
    adjacency["shape"][1] -= 1
    with pytest.raises(ValueError, match="aggregate: matmul"):
        analyze(graph)


def test_moe_contracts_active_slots_only():
    model = analyze(load_graph("moe"))
    assert model.shapes["scores"] == ("B", "T", 32)
    assert model.shapes["indices"] == ("B", "T", 4)
    assert model.nodes["selected"].inputs == ["scores", "indices"]
    assert model.nodes["dispatch"].inputs == ["tokens", "indices"]
    assert model.shapes["row"] == ("B", "T", 1, 4)
    assert model.shapes["expand"] == ("B", "T", 4, 1024)
    assert model.shapes["values"] == ("B", "T", 4, 512)
    assert model.nodes["mix"].inputs == ["row", "values"]
    assert model.shapes["mix"] == ("B", "T", 1, 512)


def test_mamba_scan_inputs_and_parallel_gate_align():
    model = analyze(load_graph("mamba"))
    shapes = model.shapes
    assert model.nodes["scan"].inputs == ["local", "write", "read", "delta"]
    assert shapes["write"] == shapes["read"] == ("B", "L", 16)
    assert shapes["scalar"] == ("B", "L", 1)
    assert shapes["local"] == shapes["delta"] == shapes["scan"] == ("B", "L", 2048)
    assert model.nodes["product"].inputs == ["scan", "silu"]
    assert shapes["scan"] == shapes["silu"] == shapes["product"]
    assert shapes["tokens"] == shapes["project"] == shapes["output"]
