"""Command line entry point."""

import argparse
import json
from pathlib import Path

from .graph import analyze
from .model import Architecture
from .render import render
from .sources import inspect_source
from .torch_import import import_sequential


def depth_value(value: str) -> int | None:
    if value == "all":
        return None
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("depth must be a non-negative integer or all")
    return int(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="archmaster", description="Draw a neural network from a tensor graph."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema", help="print the JSON Schema")
    inspect = commands.add_parser(
        "inspect", help="read a page of a local PDF, image or source file"
    )
    inspect.add_argument("source", type=Path)
    inspect.add_argument("--page", type=int, default=1)
    inspect.add_argument("--preview", type=Path, help="PNG preview of the source for inspection")
    code = commands.add_parser(
        "import", help="parse a literal torch.nn.Sequential without execution"
    )
    code.add_argument("source", type=Path)
    code.add_argument("--shape", required=True, help="e.g. B,3,32,32")
    code.add_argument("-o", "--output", required=True, type=Path)
    validate = commands.add_parser(
        "validate", help="check the graph and report every node's dimensions"
    )
    validate.add_argument("source", type=Path)
    draw = commands.add_parser("render", help="validate and draw an SVG or PNG")
    draw.add_argument("source", type=Path)
    draw.add_argument("-o", "--output", type=Path, required=True)
    draw.add_argument(
        "--depth", type=depth_value, default=0, help="levels to expand, 0 (default) or all"
    )
    draw.add_argument("--focus", help="block path, e.g. encoder/attention")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            print(json.dumps(Architecture.model_json_schema(), indent=2))
            return
        destination = getattr(args, "output", None) or getattr(args, "preview", None)
        if destination and args.source.resolve() == destination.resolve():
            raise ValueError("use a different file for output")
        if args.command == "inspect":
            text, png = inspect_source(args.source, args.page, bool(args.preview))
            print(text)
            if args.preview:
                if not png or args.preview.suffix.lower() != ".png":
                    raise ValueError("preview requires an image or PDF source and .png output")
                args.preview.parent.mkdir(parents=True, exist_ok=True)
                args.preview.write_bytes(png)
            return
        if args.command == "import":
            if args.output.suffix.lower() != ".json":
                raise ValueError("choose a .json output")
            dims = [int(x) if x.isdecimal() else x for x in map(str.strip, args.shape.split(","))]
            graph = import_sequential(
                args.source.read_text(encoding="utf-8-sig"), dims, args.source.stem
            )
            analyze(graph)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
            print(args.output)
            return
        result = analyze(Architecture.model_validate_json(args.source.read_bytes()))
        if args.command == "validate":
            print(json.dumps(result.report(), indent=2))
        else:
            print(render(result, args.output, focus=args.focus, depth=args.depth))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
