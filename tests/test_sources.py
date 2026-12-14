from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from architecture_master.sources import inspect_source
from architecture_master.torch_import import import_sequential


def test_image_preview_has_bounded_dimensions_and_removes_metadata(tmp_path):
    source = tmp_path / "input.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "metadata")
    Image.new("RGB", (2400, 1200), "blue").save(source, pnginfo=info)
    text, data = inspect_source(source)
    assert "2400 × 1200" in text
    with Image.open(BytesIO(data)) as preview:
        assert preview.format == "PNG"
        assert preview.size == (1600, 800)
        assert "Comment" not in preview.info
    assert inspect_source(source, preview=False) == (text, None)
    with pytest.raises(ValueError, match="outside"):
        inspect_source(source, page=2)


def test_pdf_page_selection_and_rendering(tmp_path):
    path = tmp_path / "paper.pdf"
    first = Image.new("RGB", (100, 100), "white")
    second = Image.new("RGB", (200, 400), "black")
    first.save(path, save_all=True, append_images=[second])
    text, data = inspect_source(path, page=2)
    assert text.startswith("Page 2/2")
    with Image.open(BytesIO(data)) as page:
        assert page.width < page.height
        assert page.convert("L").getpixel((50, 50)) < 10
    assert inspect_source(path, preview=False)[1] is None
    with pytest.raises(ValueError, match="outside"):
        inspect_source(path, page=3)


def test_text_pages_retain_absolute_line_numbers(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("pass\n" * 120 + "x = 5", encoding="utf-8")
    assert inspect_source(path, page=2) == ("Page 2/2\n121: x = 5", None)
    with pytest.raises(ValueError, match="outside"):
        inspect_source(path, page=0)


@pytest.mark.parametrize("filename", ["bad.pdf", "bad.png", "bad.unknown"])
def test_invalid_source(tmp_path, filename):
    source = tmp_path / filename
    source.write_bytes(b"bad")
    with pytest.raises(ValueError):
        inspect_source(source)


def test_static_import_with_aliases_and_literals():
    source = """
import torch.nn as layers
from torch.nn import Linear as Dense
model = layers.Sequential(
    Dense(8, out_features=4, bias=False),
    layers.LayerNorm(4),
    layers.Softmax(dim=-1),
)
"""
    graph = import_sequential(source, ["B", 8], name="Tiny")
    assert graph["name"] == "Tiny"
    x, dense, norm, softmax = graph["nodes"]
    assert x["shape"] == ["B", 8]
    assert dense["params"] == {"in_features": 8, "out_features": 4}
    assert norm["inputs"] == [dense["id"]]
    assert norm["params"] == {"normalized_shape": [4]}
    assert softmax["params"] == {"dim": -1}
    assert softmax["evidence"] == "Python line 7"


def test_static_import_does_not_execute_code(tmp_path):
    marker = tmp_path / "marker"
    operation = f"open({str(marker)!r}, 'w')"
    import_sequential(operation + "\nnn.Sequential(nn.ReLU())", [1])
    with pytest.raises(ValueError, match="literal"):
        import_sequential(f"nn.Sequential(nn.Linear({operation}, 2))", [1])
    assert not marker.exists()


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("nn.Sequential(", "Cannot parse"),
        ("nn.Sequential(nn.Sequential(nn.Identity()))", "found 2"),
        ("nn.Sequential(*layers)", "unsupported layer"),
        ("nn.Sequential(nn.LSTM(1,2))", "LSTM"),
        ("nn.Sequential(nn.MaxPool2d(2, ceil_mode=True))", "ceil_mode"),
        ("nn.Sequential(nn.MaxPool2d(2, return_indices=True))", "return_indices"),
        ('nn.Sequential(nn.Conv2d(3, 5, 3, padding="same"))', "padding"),
        ("nn.Sequential(nn.Linear(4))", "missing out_features"),
        ("nn.Sequential(nn.Linear(4, 8, in_features=4))", "duplicate"),
    ],
)
def test_unsupported_constructors_fail_loudly(source, message):
    with pytest.raises(ValueError, match=message):
        import_sequential(source, ["B", 4])


def test_classifier_shapes():
    from architecture_master import analyze

    source = Path(__file__).parents[1] / "examples" / "classifier.py"
    graph = import_sequential(source.read_text(), ["B", 3, 32, 32])
    shapes = analyze(graph).shapes
    assert shapes["conv2d_1"] == ("B", 16, 32, 32)
    assert shapes["max_pool2d_3"] == ("B", 16, 16, 16)
    assert shapes["flatten_5"] == ("B", 256)
    assert shapes["linear_6"] == ("B", 10)


def test_dilated_pooling_after_asymmetric_conv():
    from architecture_master import analyze

    graph = import_sequential(
        "nn.Sequential(nn.Conv2d(3, 6, 3, padding=(0, 1)), nn.MaxPool2d(2, dilation=2))",
        ["B", 3, 12, 12],
    )
    shapes = analyze(graph).shapes
    assert shapes["conv2d_1"] == ("B", 6, 10, 12)
    assert shapes["max_pool2d_2"] == ("B", 6, 4, 5)
