import json
from pathlib import Path

import pytest

from architecture_master import analyze
from architecture_master.forward import import_module

HEAD = """import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    def forward(self, logits):
        return F.log_softmax(logits, dim=1)
"""


def test_functional_log_softmax_keeps_class_axis_and_location():
    graph = import_module(HEAD, "Head", ["B", 10], filename="digits/head.py")
    model = analyze(graph)
    node = model.nodes[model.outputs[0]]
    assert node.op == "log_softmax"
    assert node.params == {"dim": 1}
    assert node.evidence == "digits/head.py:6"
    assert model.shapes[node.id] == ("B", 10)


def test_functional_log_softmax_rejects_missing_axis():
    with pytest.raises(ValueError, match="invalid axis 2 for rank 2"):
        analyze(import_module(HEAD.replace("dim=1", "dim=2"), "Head", ["B", 10]))


def test_mnist_gallery_matches_classifier_and_source_locations():
    model = analyze(json.loads(Path("examples/gallery/mnist.json").read_bytes()))
    assert model.graph.source == "mnist/main.py:Net"
    assert not model.report()["unchecked"]
    assert [n.evidence.split()[0] for n in model.nodes.values()] == [
        f"mnist/main.py:{line}" for line in range(20, 33)
    ]
    assert model.nodes["linear_8"].evidence.endswith("(layer defined at line 17)")
    assert model.shapes["max_pool2d_5"] == ("B", 64, 12, 12)
    assert model.shapes["flatten_7"] == ("B", 64 * 12 * 12)
    assert model.outputs == ["log_softmax_12"]
    assert model.shapes["log_softmax_12"] == ("B", 10)
