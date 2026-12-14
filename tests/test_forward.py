import textwrap

import pytest

from architecture_master import analyze
from architecture_master.forward import import_module

SOURCE = """import torch
from torch import nn
import torch.nn.functional as F

class Skip(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8))

    def forward(self, x):
        y = self.branch(x)
        return F.relu(x + y)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.residual = Skip()
        self.head = nn.Linear(16, 5)

    def forward(self, image):
        a = self.stem(image)
        b = self.residual(a)
        y = torch.cat([a, b], dim=1)
        y = F.adaptive_avg_pool2d(y, (1, 1))
        return self.head(torch.flatten(y, 1))
"""


def test_nested_residual_module_with_line_evidence():
    graph = import_module(SOURCE, "Model", ["B", 3, 16, 16], filename="net/model.py")
    analysis = analyze(graph)
    assert graph["source"] == "net/model.py"
    assert set(graph["blocks"]) == {"stem", "residual", "residual/branch"}
    assert analysis.shapes[analysis.outputs[0]] == ("B", 5)
    nodes = list(analysis.nodes.values())
    assert nodes[5].op == "add"
    assert nodes[5].inputs == [nodes[2].id, nodes[4].id]
    assert nodes[7].op == "concat"
    assert nodes[7].inputs == [nodes[2].id, nodes[6].id]
    assert all(n.evidence.startswith("net/model.py:") for n in nodes)
    assert "net/model.py:11" in nodes[3].evidence
    assert "line 8" in nodes[3].evidence


def test_repeated_block_calls_and_unused_results():
    source = SOURCE.replace("b = self.residual(a)", "b = self.stem(image)")
    source = source.replace(
        "a = self.stem(image)", "unused = self.head(image)\n        a = self.stem(image)"
    )
    analysis = analyze(import_module(source, "Model", ["B", 3, 16, 16]))
    assert set(analysis.members) == {"stem", "stem_2"}
    assert len(analysis.outputs) == 1
    assert analysis.shapes[analysis.outputs[0]] == ("B", 5)


def _import(body, shape=None):
    source = """
import torch.nn as layers
from torch.nn.functional import relu as activate

class Net(layers.Module):
    def forward(self, x):
"""
    return analyze(
        import_module(source + textwrap.indent(body, "        "), "Net", shape or [2, 3])
    )


@pytest.mark.parametrize(
    ("body", "shape"),
    [
        ("return activate(x).flatten()", (6,)),
        ("return x.permute(1,0)", (3, 2)),
        ("return x @ x.permute(1,0)", (2, 2)),
        ("x = x.relu()\nreturn torch.add(x, x).flatten(start_dim=1)", (2, 3)),
        ("return torch.cat((x, x), 1)", (2, 6)),
    ],
)
def test_forward_operations(body, shape):
    a = _import(body)
    assert a.shapes[a.outputs[0]] == shape


@pytest.mark.parametrize(
    "body",
    [
        "if x:\n    return x\nreturn activate(x)",
        "for i in range(3):\n    x = activate(x)\nreturn x",
        "return x if training else x.relu()",
        "return self.missing(x)",
        "return torch.cat((x,x), axis=1)",
        "return x.reshape(-1, 2)",
    ],
)
def test_dynamic_or_unknown_operations_report_source_line(body):
    with pytest.raises(ValueError, match=r"Line \d+: unsupported"):
        _import(body)


def test_constructor_control_flow_and_recursion():
    source = SOURCE.replace("self.residual = Skip()", "self.residual = Model()")
    with pytest.raises(ValueError, match="recursive"):
        import_module(source, "Model", [1, 3, 8, 8])
    source = SOURCE.replace("self.residual = Skip()", "if flag: self.residual = Skip()")
    with pytest.raises(ValueError, match="control flow"):
        import_module(source, "Model", [1, 3, 8, 8])


def test_import_does_not_run_top_level_or_embedded_code(tmp_path):
    path = tmp_path / "do_not_create"
    expression = f"open({str(path)!r}, 'w')"
    import_module(expression + "\n" + SOURCE, "Model", [1, 3, 8, 8])
    with pytest.raises(ValueError, match="literal"):
        import_module(
            SOURCE.replace("Linear(16, 5)", f"Linear(16, {expression})"), "Model", [1, 3, 8, 8]
        )
    assert not path.exists()
