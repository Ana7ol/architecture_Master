"""Check the downloadable artifact, including examples added after the initial release."""

import subprocess
import sys
import zipfile


def test_demo_archive(tmp_path):
    target = tmp_path / "models.zip"
    subprocess.run([sys.executable, "scripts/release_demos.py", target], check=True)
    with zipfile.ZipFile(target) as bundle:
        assert bundle.testzip() is None
        models = {"transformer", "resnet", "classifier", "residual", "mnist", "deepseek"}
        for slug in ("mnist", "deepseek"):
            assert bundle.read(f"{slug}/{slug}.arch").decode().find("model(") >= 0
        assert {file.partition("/")[0] for file in bundle.namelist()} == models
        for model in models:
            for file in ("index.html", "model.json", "report.json", "overview.svg", "pipeline.svg"):
                assert bundle.getinfo(f"{model}/{file}").file_size > 0
