"""Rebuild the documentation directly from the paper graphs and classifier code."""

import json
from pathlib import Path

from architecture_master import import_sequential, load_graph, render

HERE = Path(__file__).resolve().parent


def gallery():
    transformer = json.loads((HERE / "transformer.json").read_text(encoding="utf-8"))
    resnet = json.loads((HERE / "resnet.json").read_text(encoding="utf-8"))
    classifier = import_sequential(
        (HERE / "classifier.py").read_text(encoding="utf-8"), ["B", 3, 32, 32], "classifier"
    )
    return [
        ("transformer", transformer, None),
        ("cross-attention", transformer, "decoder/cross"),
        ("resnet", resnet, None),
        ("downsampling", resnet, "conv3/transition"),
        ("classifier", classifier, None),
    ]


if __name__ == "__main__":
    for name, graph, focus in gallery():
        render(graph, HERE.parent / "docs" / "diagrams" / f"{name}.svg", focus=focus)
    render(
        json.loads((HERE / "resnet.json").read_text(encoding="utf-8")),
        HERE.parent / "docs" / "diagrams" / "resnet-volumes.svg",
        style="volumes",
    )
    render(
        json.loads((HERE / "transformer.json").read_text(encoding="utf-8")),
        HERE.parent / "docs" / "diagrams" / "transformer-pipeline.svg",
        style="pipeline",
    )

    for slug, source, focus in [
        ("mnist", "mnist.arch", None),
        ("deepseek", "deepseek.arch", None),
        ("routing", "deepseek.arch", "sparse/moe"),
    ]:
        render(
            load_graph(HERE / "gallery" / source),
            HERE.parent / "docs" / "diagrams" / f"{slug}.svg",
            style="pipeline",
            focus=focus,
        )
