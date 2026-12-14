import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master import analyze, render_html, render_pipeline


def gallery(name):
    return analyze(json.loads(Path(f"examples/gallery/{name}.json").read_bytes()))


@pytest.mark.parametrize(
    "name,focus",
    [("vit", "encoder/attention"), ("bert", "encoder/attention"), ("unet", "up4/merge")],
)
def test_gallery_views_draw_tensors_from_graph(name, focus):
    model = gallery(name)
    assert all(n.evidence for n in model.nodes.values())
    assert focus in render_html(model)
    for path in (None, focus):
        svg = ElementTree.fromstring(render_pipeline(model, focus=path))
        assert not any(e.tag.endswith("image") for e in svg.iter())
        if path:
            ids = {e.get("data-node") for e in svg.findall(".//*[@data-node]")}
            assert model.members[path] <= ids


@pytest.mark.parametrize("name,length", [("vit", 197), ("bert", "T")])
def test_encoder_head_geometry(name, length):
    model = gallery(name)
    shapes = model.shapes
    encoder = model.graph.blocks["encoder"]
    assert (encoder.repeat, encoder.state) == (12, "tokens_in")
    assert shapes["tokens_in"] == shapes["joined"] == ("B", length, 768)
    assert shapes["q"] == shapes["v"] == shapes["context"] == ("B", 12, length, 64)
    assert shapes["k"] == ("B", 12, 64, length)
    assert shapes["scores"] == shapes["weights"] == ("B", 12, length, length)
    assert model.nodes["scaled"].params["factor"] == 1 / 64**0.5
    assert model.nodes["weights"].params["dim"] == -1
    assert shapes["expand"] == ("B", length, 3072)


def test_vit_patch_order_pre_norm_and_class_slice():
    model = gallery("vit")
    shapes = model.shapes
    nodes = model.nodes
    assert shapes["grid"] == ("B", 3, 14, 16, 14, 16)
    assert nodes["reorder"].params["dims"] == [0, 2, 4, 3, 5, 1]
    assert shapes["pixels"] == ("B", 14 * 14, 16 * 16 * 3)
    assert nodes["sequence"].inputs == ["cls", "patch_vectors"]
    assert nodes["q_projection"].inputs == ["attention_norm"]
    assert nodes["expand"].inputs == ["ffn_norm"]
    assert model.report()["unchecked"] == []
    assert nodes["class_state"].inputs == model.exits["encoder"]
    batch, length, width = shapes[nodes["class_state"].inputs[0]]
    assert length == 1 + shapes["pixels"][1]
    assert shapes["class_state"] == (batch, width)
    assert nodes["final_norm"].inputs == ["class_state"]
    assert model.outputs == ["logits"] and shapes["logits"] == ("B", 1000)


def test_bert_three_embeddings_and_post_norm():
    model = gallery("bert")
    nodes = model.nodes
    assert model.report()["unchecked"] == []
    assert nodes["sum_embeddings"].inputs == ["word", "segment", "position"]
    assert nodes["tokens_in"].inputs == ["sum_embeddings"]
    assert nodes["attention_norm"].inputs == ["attention_add"]
    assert nodes["ffn_norm"].inputs == ["ffn_add"]
    assert model.outputs == ["features"]
    assert model.shapes["features"] == ("B", "T", 768)


def test_unet_skip_crops_and_upconvolutions_match_figure_one():
    model = gallery("unet")
    shapes = model.shapes
    assert shapes["bridge_relu2"] == ("B", 1024, 28, 28)
    previous = "bridge_relu2"
    custom = set()
    for level, border, side in [(4, 4, 56), (3, 16, 104), (2, 40, 200), (1, 88, 392)]:
        skip = f"down{level}_relu2"
        up, crop = f"up{level}_upconv", f"up{level}_crop"
        custom.update([up, crop])
        assert model.nodes[up].inputs == [previous]
        assert model.nodes[crop].inputs == [skip]
        batch, channels, height, width = shapes[previous]
        assert shapes[up] == (batch, channels // 2, height * 2, width * 2)
        assert shapes[crop] == shapes[up] == ("B", channels // 2, side, side)
        assert shapes[skip] == ("B", channels // 2, side + 2 * border, side + 2 * border)
        assert shapes[f"up{level}_concat"] == ("B", channels, side, side)
        previous = f"up{level}_relu2"
        assert shapes[previous] == ("B", channels // 2, side - 4, side - 4)
    assert set(model.report()["unchecked"]) == custom
    assert model.outputs == ["logits"] and shapes["logits"] == ("B", 2, 388, 388)
