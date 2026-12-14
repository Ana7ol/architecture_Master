"""The text form uses the same graph, shape checker and renderers as JSON."""

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master import analyze, build_project, compile_arch, load_graph, render_svg
from architecture_master.cli import main
from architecture_master.language import EXAMPLE
from architecture_master.view import project

GALLERY = Path("examples/gallery")


def test_match_real_import():
    imported = analyze(load_graph(GALLERY / "mnist.json"))
    scripted = analyze(load_graph(GALLERY / "mnist.arch"))
    for result in (imported, scripted):
        assert len(result.nodes) == 13
        assert not result.report()["unchecked"]
        assert all(n.evidence for n in result.graph.nodes)
    assert [(n.op, scripted.shapes[n.id]) for n in scripted.graph.nodes] == [
        (n.op, imported.shapes[n.id]) for n in imported.graph.nodes
    ]
    assert len(project(scripted).cards) == 6
    assert len(project(scripted, None).cards) == 13


def test_complex_source():
    result = analyze(load_graph(GALLERY / "deepseek.arch"))
    assert len(result.nodes) == 101
    assert all(n.evidence for n in result.graph.nodes)
    assert result.report()["unchecked"] == ["picks", "weights", "slots"]
    assert result.outputs == ["logits"]
    assert result.shapes["logits"] == ("B", 129280)
    assert [result.graph.blocks[b].repeat for b in ("dense", "sparse")] == [3, 58]
    for name in ("first", "second"):
        assert result.shapes[f"{name}_compressed"] == ("B", "T", 512)
        assert result.shapes[f"{name}_k"] == ("B", "T", 128, 192)
        assert result.shapes[f"{name}_scores"] == ("B", 128, "T", "T")
        assert result.shapes[f"{name}_joined"] == ("B", "T", 16384)
    assert result.shapes["routed_product"] == ("B", "T", 8, 2048)
    assert result.shapes["shared_product"] == ("B", "T", 2048)
    assert result.shapes["mix"] == result.shapes["shared"] == ("B", "T", 7168)
    for focus in [None, *result.graph.blocks]:
        tree = ElementTree.fromstring(render_svg(result, focus=focus, style="pipeline"))
        assert not any(n.tag.endswith(("image", "foreignObject", "script")) for n in tree.iter())


def test_cli_and_project(tmp_path, capsys):
    source = tmp_path / "example.arch"
    source.write_text(EXAMPLE)
    target = tmp_path / "out.json"
    main(["compile", str(source), "-o", str(target)])
    assert load_graph(target) == load_graph(source)
    with pytest.raises(SystemExit):
        main(["compile", str(source), "-o", str(target)])
    capsys.readouterr()
    main(["validate", str(source)])
    assert json.loads(capsys.readouterr().out)["shapes"]["y"] == ["B", 64]
    main(["render", str(source), "-o", str(tmp_path / "view.svg"), "--focus", "layer"])
    assert "Residual layer" in (tmp_path / "view.svg").read_text()
    (tmp_path / "architecture.toml").write_text('[model]\nentry = "example.arch"')
    assert build_project(tmp_path, tmp_path / "demo")["outputs"] == {"y": ["B", 64]}


def test_state_and_assertion():
    graph = compile_arch("""model("Stack")
x = input([B, 8])
memory = input([B, 2])
with block("stack", "Stack", repeat=2, state="x", evidence="paper p. 5"):
    h = linear(memory, out_features=8)
    y = add(x, h, expect=[B, 8])
""")
    assert graph.blocks["stack"].state == "x"
    assert graph.nodes[-1].evidence == "paper p. 5"
    with pytest.raises(ValueError, match="Line 5: y: asserted"):
        compile_arch(EXAMPLE.replace("expect=[B, 64]", "expect=[B, 32]"))


@pytest.mark.parametrize(
    "line",
    [
        "x = input([B, 8])",
        "z = linear(missing, out_features=2)",
        "z = torch.relu(x)",
        "import os",
        'z = open("leak")',
        "z = input([f()])",
        "z = linear(x, out_features=4+4)",
        "z = linear(x, out_features=True)",
        "z = relu(x, label='a', label='b')",
        "z = relu(*x)",
        "z = relu(x, **kw)",
        "z = slice(x, dim=-1, start=0, stop=9)",
        "z = expand(x, dim=1, size=6)",
        "z = rms_norm(x, normalized_shape=7)",
        "z = mul(x)",
        "z = select(x, dim=-3, index=0)",
        "z = select(x, dim=0, index=2)",
        "z = select(x, dim=-1, index=8)",
        "z = rope(x, dim=1)",
        "z = custom(x, label='Unknown')",
        "with block('bad/path','Bad'):\n    z = relu(x)",
    ],
)
def test_bad_language(line):
    with pytest.raises(ValueError):
        compile_arch('model("Bad")\nx = input([B, 8])\n' + line)


@pytest.mark.parametrize(
    "source",
    [
        "def f(x):\n    a = f(x)\n    return a\nx = input([B, 2])\ny = f(x)",
        "def f(x):\n    a = relu(x)\n    return x\nx = input([B, 2])\ny = f(x)",
        "def f(x):\n    a = relu(x)\n    return a\nx = input([B, 2])",
        "x = input([B, 3])\ny = rope(x)",
        "x = input(",
        "#" * 262145,
    ],
)
def test_bad_program(source):
    with pytest.raises(ValueError):
        compile_arch('model("Invalid")\n' + source)


def test_no_execution(tmp_path):
    path = tmp_path / "marker"
    with pytest.raises(ValueError):
        compile_arch(f"""model("Never")
x = input([B, 8])
y = relu(x, label=__import__("pathlib").Path("{path}").touch())""")
    assert not path.exists()


def test_swiglu_import_and_source_diagnostic(tmp_path):
    src = """import torch.nn as nn
import torch.nn.functional as F
class Gate(nn.Module):
    def __init__(self):
        self.norm = nn.RMSNorm(8)
        self.up = nn.Linear(8, 8)
    def forward(self, x):
        x = self.norm(x)
        return F.silu(self.up(x)) * x
"""
    path = tmp_path / "model.py"
    path.write_text(src)
    kwargs = {"entry": "model.py:Gate", "input_shape": ["B", 8]}
    result = build_project(tmp_path, tmp_path / "good", **kwargs)
    assert list(result["outputs"].values()) == [["B", 8]]
    path.write_text(src.replace("Linear(8, 8)", "Linear(8, 6)"))
    with pytest.raises(ValueError, match=r"mul requires identical shapes.*model.py:9"):
        build_project(tmp_path, tmp_path / "bad", **kwargs)
