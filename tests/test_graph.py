import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master import analyze, render_svg
from architecture_master.cli import main
from architecture_master.view import project


def paper(name):
    return json.loads((Path(__file__).parents[1] / "examples" / f"{name}.json").read_text())


def test_independent_source_and_target_lengths():
    raw = json.dumps(paper("transformer"))
    graph = json.loads(raw.replace('"B"', "3").replace('"S"', "13").replace('"T"', "17"))
    result = analyze(graph)
    assert result.shapes["enc_scores"] == (3, 8, 13, 13)
    assert result.shapes["masked_scores"] == (3, 8, 17, 17)
    assert result.shapes["cross_scores"] == (3, 8, 17, 13)
    assert result.shapes["cross_context"] == (3, 8, 17, 64)
    assert result.shapes["probabilities"] == (3, 17, 32000)


def test_resnet_stage_transitions():
    result = analyze(paper("resnet"))
    for stage, channels, side in [(2, 64, 56), (3, 128, 28), (4, 256, 14), (5, 512, 7)]:
        assert result.shapes[f"conv{stage}_out"] == ("B", channels, side, side)
    assert result.shapes["probabilities"] == ("B", 1000)


@pytest.mark.parametrize(
    ("name", "node", "patch", "error"),
    [
        ("transformer", "cross_kt", {"dims": [0, 1, 2, 3]}, "cross_scores: matmul"),
        ("resnet", "conv3_down_proj", {"stride": 1}, "conv3_down_add: add"),
        ("transformer", "enc_q_split", {"shape": ["B", "T", 8, 64]}, "reshape changes"),
        ("transformer", "enc_q", {"dims": [0, 2, 1, 1]}, "duplicate axes"),
        ("resnet", "conv1", {"groups": 4}, "groups"),
        ("resnet", "conv1", {"padding": [-1, 0]}, "padding"),
        ("resnet", "conv1", {"kernal": 3}, "unknown parameters"),
    ],
)
def test_bad_models(name, node, patch, error):
    graph = paper(name)
    next(n for n in graph["nodes"] if n["id"] == node)["params"].update(patch)
    with pytest.raises(ValueError, match=error):
        analyze(graph)


X = {"id": "x", "op": "input", "shape": ["B", 8]}


@pytest.mark.parametrize(
    ("nodes", "error"),
    [
        ([X, X], "duplicate"),
        ([{"id": "x", "op": "relu", "inputs": ["y"]}], "unknown input"),
        ([{"id": "x", "op": "relu", "inputs": ["x"]}], "cycle"),
        ([{**X, "block": "absent"}], "undeclared block"),
        ([{**X, "shape": [False, 4]}], "validation error"),
        ([{**X, "shape": [0]}], "validation error"),
        ([X, {"id": "y", "op": "relu", "inputs": ["x"], "shape": ["B", 7]}], "asserted"),
        ([X, {"id": "y", "op": "softmax", "inputs": ["x"], "params": {"dim": 2}}], "axis"),
        ([X, {"id": "y", "op": "custom", "inputs": ["x"], "label": "Opaque"}], "requires shape"),
    ],
)
def test_invalid_contracts(nodes, error):
    with pytest.raises(ValueError, match=error):
        analyze({"name": "Example", "nodes": nodes})


def test_repeated_block_must_preserve_shape():
    graph = paper("transformer")
    graph["blocks"]["prediction"]["repeat"] = 2
    with pytest.raises(ValueError, match="preserve"):
        analyze(graph)


def test_unordered_nodes_concat_and_custom_evidence():
    result = analyze(
        {
            "name": "Pair",
            "nodes": [
                {"id": "y", "op": "concat", "inputs": ["x", "h"], "params": {"dim": -1}},
                {
                    "id": "h",
                    "op": "custom",
                    "inputs": ["x"],
                    "label": "Unknown",
                    "shape": ["B", 10],
                },
                X,
            ],
        }
    )
    assert result.report()["unchecked"] == ["h"]
    assert result.shapes["y"] == ("B", 18)


def test_block_projection_preserves_cross_connections():
    a = analyze(paper("transformer"))
    overview = project(a)
    assert set(overview.cards["block:decoder"].inputs) == {"block:target", "block:encoder"}
    assert overview.cards["block:encoder"].repeat == 6
    attention = project(a, focus="decoder/cross")
    assert set(attention.cards) == a.members["decoder/cross"] | {"masked_norm", "enc_ffn_norm"}
    assert attention.outputs == {"cross_out"}
    assert set(project(a, depth=None).cards) == set(a.nodes)
    with pytest.raises(ValueError, match="unknown block"):
        project(a, focus="missing")


@pytest.mark.parametrize("name", ["resnet", "transformer"])
def test_all_paper_views_are_original_valid_svg(name):
    a = analyze(paper(name))
    assert not a.report()["unchecked"]
    for options in [{"depth": 1}, {"depth": None}, {}, *({"focus": b} for b in a.graph.blocks)]:
        svg = render_svg(a, **options)
        document = ElementTree.fromstring(svg)
        assert not any(
            e.tag.endswith(("image", "script", "foreignObject")) for e in document.iter()
        )
        assert "data:image" not in svg
        assert svg == render_svg(a, **options)
        items = {e.attrib["data-node"] for e in document.findall(".//*[@data-node]")}
        assert items == set(project(a, **options).cards)
        for edge in document.findall(".//*[@data-from]"):
            assert {edge.attrib["data-from"], edge.attrib["data-to"]} <= items


def test_svg_escapes_text():
    graph = {"name": "A&B", "nodes": [{**X, "label": "</text><script>1</script>"}]}
    svg = render_svg(graph)
    ElementTree.fromstring(svg)
    assert "<script>" not in svg


def test_cli_import_validate_render(tmp_path, capsys):
    graph = str(tmp_path / "out.json")
    main(["import", "examples/classifier.py", "--shape", "B,3,32,32", "-o", graph])
    capsys.readouterr()
    main(["validate", graph])
    assert json.loads(capsys.readouterr().out)["shapes"]["linear_6"] == ["B", 10]
    image = tmp_path / "outputs/test.png"
    main(["render", graph, "--depth", "all", "-o", str(image)])
    assert image.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(SystemExit):
        main(["render", graph, "-o", graph])
    assert json.loads(Path(graph).read_text())["name"] == "classifier"


def test_pdf_control_characters_do_not_break_svg_metadata():
    graph = {"name": "PDF\x0c example", "nodes": [{**X, "evidence": "Fig\x02 1 < 2 & 3"}]}
    svg = render_svg(graph)
    root = ElementTree.fromstring(svg)
    assert "Fig  1 < 2 & 3" in "".join(root.itertext())
    assert graph["nodes"][0]["evidence"].startswith("Fig\x02")


def test_nested_collapse_cycle_detected_before_rendering():
    graph = {
        "name": "Reentry",
        "blocks": {"outer": {"label": "Outer"}, "outer/tower": {"label": "Tower"}},
        "nodes": [
            {**X, "block": "outer/tower"},
            {"id": "h", "op": "relu", "inputs": ["x"], "block": "outer"},
            {"id": "out", "op": "relu", "inputs": ["h"], "block": "outer/tower"},
        ],
    }
    with pytest.raises(ValueError, match=r"depth 1 creates a cycle.*outer/tower"):
        analyze(graph)
    graph["nodes"][-1]["block"] = "outer"
    assert analyze(graph).outputs == ["out"]


def test_sibling_groups_cannot_create_an_apparent_cycle():
    graph = {
        "name": "Siblings",
        "blocks": {"a": {"label": "A"}, "b": {"label": "B"}},
        "nodes": [
            {**X, "block": "a"},
            {**X, "id": "y", "block": "b"},
            {"id": "z", "op": "relu", "inputs": ["x"], "block": "b"},
            {"id": "w", "op": "relu", "inputs": ["y"], "block": "a"},
        ],
    }
    with pytest.raises(ValueError, match="collapsing blocks"):
        analyze(graph)
