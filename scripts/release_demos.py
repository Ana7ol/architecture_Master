"""Reproduce the public use cases from the installed package and check their deliverables."""

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def cli(*args):
    completed = subprocess.run(
        [sys.executable, "-m", "architecture_master.cli", *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return completed.stdout


def check_model(directory, expected, unchecked=()):
    report = json.loads(cli("validate", directory / "model.json"))
    saved = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if report["shapes"] != saved["shapes"] or report["unchecked"] != list(unchecked):
        raise ValueError(
            f"{directory.name} has inconsistent shapes or unexpected custom operations"
        )
    for key, shape in expected.items():
        if shape != report["shapes"][key]:
            raise ValueError(f"{key} expected {shape}, got {report['shapes'][key]}")
    page = (directory / "index.html").read_text(encoding="utf-8")
    if "__PAYLOAD__" in page or json.dumps(report["name"]) not in page:
        raise ValueError(f"Viewer data missing in {directory.name}")
    print(
        f"{directory.name} passed with {len(report['shapes'])} tensors ({len(unchecked)} declared)"
    )


def generate(root):
    residual = root / "residual"
    cli("project", EXAMPLES / "residual_project", "-o", residual)
    check_model(residual, {"add_9": ["B", 32, 32, 32], "linear_13": ["B", 10]})
    transformer = root / "transformer"
    cli("build", EXAMPLES / "transformer.json", "-o", transformer)
    cli(
        "render",
        transformer / "model.json",
        "--focus",
        "decoder/cross",
        "-o",
        transformer / "cross-attention.svg",
    )
    check_model(
        transformer, {"cross_scores": ["B", 8, "T", "S"], "cross_context": ["B", 8, "T", 64]}
    )

    resnet = root / "resnet"
    cli("build", EXAMPLES / "resnet.json", "-o", resnet)
    cli(
        "render",
        resnet / "model.json",
        "--focus",
        "conv3/transition",
        "-o",
        resnet / "shortcut.svg",
    )
    check_model(
        resnet, {"conv3_down_proj": ["B", 128, 28, 28], "conv3_down_add": ["B", 128, 28, 28]}
    )

    classifier = root / "classifier"
    cli("build", EXAMPLES / "classifier.py", "--shape", "B,3,32,32", "-o", classifier)
    check_model(classifier, {"flatten_5": ["B", 256], "linear_6": ["B", 10]})

    for slug in ("mnist", "deepseek"):
        source = EXAMPLES / "gallery" / f"{slug}.arch"
        cli("build", source, "-o", root / slug)
        shutil.copyfile(source, root / slug / source.name)
    check_model(root / "mnist", {"vector": ["B", 9216], "digits": ["B", 10]})
    check_model(
        root / "deepseek",
        {"second_scores": ["B", 128, "T", "T"], "logits": ["B", 129280]},
        ("picks", "weights", "slots"),
    )
    files = []
    for model, extra in [
        (root / "mnist", ["mnist.arch", "volumes.svg"]),
        (root / "deepseek", ["deepseek.arch"]),
        (residual, []),
        (transformer, ["cross-attention.svg"]),
        (resnet, ["shortcut.svg", "volumes.svg"]),
        (classifier, ["volumes.svg"]),
    ]:
        for name in [
            "index.html",
            "model.json",
            "report.json",
            "overview.svg",
            "pipeline.svg",
            *extra,
        ]:
            path = model / name
            if path.suffix == ".svg":
                tree = ElementTree.parse(path)
                if tree.find(".//*[@data-node]") is None or any(
                    tag.tag.endswith(("image", "foreignObject", "script")) for tag in tree.iter()
                ):
                    raise ValueError(f"Expected original vector nodes in {path.name}")
            files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="new .zip file")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        files = generate(root)
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.archive, "x", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(root))
    print(args.archive)


if __name__ == "__main__":
    main()
