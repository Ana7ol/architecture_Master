import json
from pathlib import Path

import pytest

from architecture_master import analyze, build_project, scan_project
from architecture_master.cli import main


def test_project_graph(tmp_path, capsys):
    project = Path("examples/residual_project")
    main(["scan", str(project)])
    scan = json.loads(capsys.readouterr().out)
    assert scan["configured"] == scan["candidates"][0]["entry"] == "model.py:ResidualClassifier"
    assert scan["candidates"][0]["line"] == 7
    dest = tmp_path / "model"
    main(["project", str(project), "-o", str(dest)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["evidence"] == {"annotated": 14, "total": 14}
    graph = analyze(json.loads((dest / "model.json").read_text()))
    assert graph.nodes["add_9"].inputs == ["relu_3", "batch_norm_8"]
    assert graph.nodes["add_9"].evidence == "model.py:31"
    assert graph.shapes[graph.outputs[0]] == ("B", 10)
    assert (dest / "pipeline.svg").exists()


def test_single_candidate_and_manual_choice(tmp_path):
    code = "raise Exception('never execute')\nmodel = nn.Sequential(nn.Linear(4,8))"
    (tmp_path / "model.py").write_text(code)
    (tmp_path / "bad.py").write_text("not-python(")
    (tmp_path / "ignored.py").symlink_to(tmp_path / "model.py")
    (tmp_path / ".env.py").write_text(code)
    assert scan_project(tmp_path)["skipped"] == ["bad.py"]
    assert build_project(tmp_path, input_shape=["B", 4])["outputs"] == {"linear_1": ["B", 8]}
    (tmp_path / "alt.py").write_text(code)
    with pytest.raises(ValueError, match="specify --entry"):
        build_project(tmp_path, input_shape=[8, 4])
    (tmp_path / "architecture.toml").write_text(
        '[model]\nentry="alt.py"\ninput_shape=[8,4]\noutput="outputs/review"'
    )
    assert build_project(tmp_path)["outputs"] == {"linear_1": [8, 8]}
    with pytest.raises(FileExistsError):
        build_project(tmp_path)


def test_project_cannot_redirect_reads_or_configured_writes(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside.json").write_text("{}")
    (root / "link.json").symlink_to(tmp_path / "outside.json")
    for entry in ("../outside.json", "link.json", "/etc/passwd"):
        with pytest.raises(ValueError, match="within the project"):
            build_project(root, entry=entry)
    (root / "architecture.toml").write_text('[model]\nentry="model.json"\noutput="../write"')
    with pytest.raises(ValueError, match="within the project"):
        build_project(root)
    assert not (tmp_path / "write").exists()


def test_gru_shape_contract():
    graph = {
        "name": "Sequence",
        "nodes": [
            {"id": "x", "op": "input", "shape": ["B", "T", 64]},
            {
                "id": "y",
                "op": "gru",
                "inputs": ["x"],
                "params": {"hidden_size": 128, "input_size": 64},
            },
        ],
    }
    assert analyze(graph).shapes["y"] == ("B", "T", 128)
    graph["nodes"][1]["params"]["input_size"] = 32
    with pytest.raises(ValueError, match="width"):
        analyze(graph)
