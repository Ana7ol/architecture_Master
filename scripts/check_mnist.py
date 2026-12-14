"""Rebuild the MNIST gallery graph from a local checkout of pytorch/examples."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from architecture_master import build_project

GALLERY = Path(__file__).resolve().parents[1] / "examples/gallery/mnist.json"
SHA256 = "30a3359d1911d2d859dd090ce20be7ed132a33f508dc389f40366010b3e9ecc8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="directory containing mnist/main.py")
    args = parser.parse_args()
    source = args.checkout / "mnist/main.py"
    if not source.is_file():
        parser.error(f"Missing {source}. Check out the mnist directory as shown in docs/mnist.md.")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        parser.error(f"{source} has SHA-256 {digest}. Expected {SHA256}. See docs/mnist.md.")

    with TemporaryDirectory() as temp:
        bundle = Path(temp) / "mnist"
        build_project(
            args.checkout, bundle, entry="mnist/main.py:Net", input_shape=["B", 1, 28, 28]
        )
        traced = json.loads((bundle / "model.json").read_bytes())
    if traced != json.loads(GALLERY.read_bytes()):
        parser.error("Trace differs from examples/gallery/mnist.json. Rebuild with docs/mnist.md.")
    print(f"Verified mnist/main.py and all {len(traced['nodes'])} gallery nodes.")

    # Simulate a change in a scratch copy. Never edit the checked-out project.
    with TemporaryDirectory() as work:
        root = Path(work)
        path = root / "mnist/main.py"
        path.parent.mkdir()
        changed = source.read_text(encoding="utf-8").replace(
            "Conv2d(32, 64, 3, 1)", "Conv2d(32, 64, 5, 1)"
        )
        path.write_text(changed, encoding="utf-8")
        args = {"entry": "mnist/main.py:Net", "input_shape": ["B", 1, 28, 28]}
        try:
            build_project(root, root / "broken", **args)
        except ValueError as exc:
            if "expected 9216 input features, got 7744" not in str(exc) or "main.py:28" not in str(
                exc
            ):
                raise
            print(f"Detected the simulated kernel change: {exc}")
        else:
            raise RuntimeError("The invalid classifier passed validation")
        path.write_text(changed.replace("Linear(9216,", "Linear(7744,"), encoding="utf-8")
        result = build_project(root, root / "fixed", **args)
        if result["outputs"] != {"log_softmax_12": ["B", 10]}:
            raise RuntimeError("Unexpected output after fixing the classifier")
        print("Repaired classifier verified with 7,744 input features and 10 outputs.")


if __name__ == "__main__":
    main()
