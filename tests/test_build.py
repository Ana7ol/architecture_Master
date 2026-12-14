import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from architecture_master.build import build_model
from architecture_master.graph import analyze
from architecture_master.model import Architecture


@pytest.mark.parametrize(
    ("source", "shape", "sink", "expected", "volume"),
    [
        ("transformer.json", None, "probabilities", ["B", "T", 32000], False),
        ("resnet.json", None, "probabilities", ["B", 1000], True),
        ("classifier.py", ["B", 3, 32, 32], "linear_6", ["B", 10], True),
    ],
)
def test_build_examples(tmp_path, source, shape, sink, expected, volume):
    directory = tmp_path / "outputs" / "demo"
    manifest = build_model(Path("examples") / source, directory, input_shape=shape)
    assert json.loads(json.dumps(manifest)) == manifest
    assert manifest["outputs"] == {sink: expected}
    files = {"pipeline.svg", "model.json", "report.json", "overview.svg", "index.html"}
    if volume:
        files.add("volumes.svg")
    assert set(manifest["files"]) == files == {file.name for file in directory.iterdir()}
    checked = analyze(json.loads((directory / "model.json").read_text()))
    report = json.loads((directory / "report.json").read_text())
    assert report["shapes"][sink] == expected
    assert report["unchecked"] == manifest["unchecked"] == []
    annotations = report["evidence"]
    assert set(annotations["notes"]) | set(annotations["missing"]) == set(checked.nodes)
    assert annotations["annotated"] == len(annotations["notes"]) > 0
    assert report["evidence"]["total"] == len(checked.nodes)
    assert checked.graph.name in (directory / "index.html").read_text()
    for path in directory.glob("*.svg"):
        assert not any(e.tag.endswith("image") for e in ElementTree.parse(path).iter())


def test_in_memory_and_saved_graphs_are_equivalent(tmp_path):
    graph = {
        "name": "Feature extractor",
        "source": "paper p. 4",
        "nodes": [
            {"id": "x", "op": "input", "shape": ["B", 4]},
            {
                "id": "h",
                "op": "custom",
                "label": "Unknown mapping",
                "inputs": ["x"],
                "shape": ["B", 9],
                "evidence": "Assumed output width",
            },
        ],
    }
    baseline = tmp_path / "baseline"
    result = build_model(graph, baseline)
    assert result["unchecked"] == ["h"]
    assert result["evidence"] == {"annotated": 1, "total": 2}
    assert json.loads((baseline / "report.json").read_text())["source"] == graph["source"]
    for i, value in enumerate(
        [Architecture.model_validate(graph), analyze(graph), str(baseline / "model.json")]
    ):
        dest = tmp_path / str(i)
        build_model(value, dest)
        for file in baseline.iterdir():
            assert file.read_bytes() == (dest / file.name).read_bytes()


@pytest.mark.parametrize(
    ("source", "shape", "error"),
    [
        ("examples/classifier.py", None, "requires input_shape"),
        ("examples/transformer.json", [2, 4], "only to Python"),
        ("paper.pdf", None, "Inspect"),
        ("examples/classifier.py", ["B", 4, 32, 32], "channels"),
    ],
)
def test_invalid_build_leaves_no_directory(tmp_path, source, shape, error):
    destination = tmp_path / "bundle"
    with pytest.raises(ValueError, match=error):
        build_model(source, destination, input_shape=shape)
    assert not destination.exists()


def test_refuse_existing_paths_and_symlinks(tmp_path):
    target = tmp_path / "original"
    target.mkdir()
    original = target / "model.json"
    original.write_text("unchanged")
    link = tmp_path / "link"
    link.symlink_to(target)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "absent")
    for destination in (original, target, link, dangling):
        with pytest.raises(FileExistsError):
            build_model("examples/resnet.json", destination)
    assert list(target.iterdir()) == [original]
    assert original.read_text() == "unchanged"


def test_failed_write_leaves_no_partial_bundle(tmp_path, monkeypatch):
    destination = tmp_path / "bundle"
    real_open = Path.open

    def fail_report(path, *args, **kwargs):
        if path == destination / "report.json":
            raise OSError("no space")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_report)
    with pytest.raises(OSError, match="no space"):
        build_model("examples/transformer.json", destination)
    assert not destination.exists()
