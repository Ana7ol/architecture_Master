"""Command line entry point."""

import argparse
import json
from pathlib import Path

from .build import build_model
from .graph import analyze
from .language import load_graph
from .model import Architecture
from .project import build_project, scan_project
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

    scan = commands.add_parser("scan", help="find Python model candidates without importing code")
    project = commands.add_parser(
        "project", help="trace and visualize a model from its project folder"
    )
    for sub in (scan, project):
        sub.add_argument("directory", type=Path, nargs="?", default=Path("."))
    project.add_argument(
        "--entry", help="relative module.py:Class, sequential.py graph.json or graph.arch"
    )
    project.add_argument("--shape", help="dimensions for the Python input, e.g. B,3,32,32")
    project.add_argument("-o", "--output", type=Path, help="new output directory")
    bundle = commands.add_parser(
        "build", help="build an interactive model, editable graph, SVG and validation report"
    )
    bundle.add_argument("source", type=Path, help="graph .arch, .json or a Python nn.Sequential")
    bundle.add_argument("-o", "--output", type=Path, required=True, help="new output directory")
    bundle.add_argument("--shape", help="input dimensions for Python source, e.g. B,3,32,32")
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
    compile_cmd = commands.add_parser("compile", help="compile a .arch diagram to editable JSON")
    compile_cmd.add_argument("source", type=Path)
    compile_cmd.add_argument("-o", "--output", type=Path, help="new .json file (default stdout)")
    validate = commands.add_parser(
        "validate", help="check the graph and report every node's dimensions"
    )
    validate.add_argument("source", type=Path)
    draw = commands.add_parser("render", help="export SVG, PNG, interactive HTML or Manim MP4")
    draw.add_argument("source", type=Path)
    draw.add_argument("-o", "--output", type=Path, required=True)
    draw.add_argument(
        "--depth", type=depth_value, default=0, help="levels to expand, 0 (default) or all"
    )
    draw.add_argument(
        "--style",
        choices=["flow", "pipeline", "volumes"],
        default="flow",
        help="static SVG or PNG style",
    )
    draw.add_argument("--focus", help="block path, e.g. encoder/attention")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            print(json.dumps(Architecture.model_json_schema(), indent=2))
            return
        if args.command == "scan":
            print(json.dumps(scan_project(args.directory), indent=2))
            return
        if args.command in {"project", "build", "import"}:
            dims = (
                [int(x) if x.isdecimal() else x for x in map(str.strip, args.shape.split(","))]
                if args.shape
                else None
            )
        if args.command == "project":
            print(
                json.dumps(
                    build_project(args.directory, args.output, entry=args.entry, input_shape=dims),
                    indent=2,
                )
            )
            return
        destination = getattr(args, "output", None) or getattr(args, "preview", None)
        if destination and args.source.resolve() == destination.resolve():
            raise ValueError("use a different file for output")
        if args.command == "compile":
            if args.source.suffix.lower() != ".arch":
                raise ValueError("compile needs an .arch file")
            data = load_graph(args.source).model_dump_json(indent=2, exclude_defaults=True)
            if args.output:
                if args.output.suffix.lower() != ".json":
                    raise ValueError("choose a .json output")
                args.output.parent.mkdir(exist_ok=True, parents=True)
                with args.output.open("x", encoding="utf-8") as file:
                    file.write(data + "\n")
                print(args.output)
            else:
                print(data)
            return
        if args.command == "inspect":
            text, png = inspect_source(args.source, args.page, bool(args.preview))
            print(text)
            if args.preview:
                if not png or args.preview.suffix.lower() != ".png":
                    raise ValueError("preview requires an image or PDF source and .png output")
                args.preview.parent.mkdir(parents=True, exist_ok=True)
                args.preview.write_bytes(png)
            return
        if args.command in {"build", "import"}:
            if args.command == "build":
                print(json.dumps(build_model(args.source, args.output, input_shape=dims), indent=2))
                return
            if not dims:
                raise ValueError("input shape is required")
            if args.output.suffix.lower() != ".json":
                raise ValueError("choose a .json output")
            graph = import_sequential(
                args.source.read_text(encoding="utf-8-sig"), dims, args.source.stem
            )
            analyze(graph)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
            print(args.output)
            return
        result = analyze(load_graph(args.source))
        if args.command == "validate":
            print(json.dumps(result.report(), indent=2))
        else:
            print(render(result, args.output, focus=args.focus, depth=args.depth, style=args.style))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
