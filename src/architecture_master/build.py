"""Build an editable, reviewable model bundle with a single validation pass."""

import json
from contextlib import ExitStack
from pathlib import Path

from .explorer import render_html
from .graph import Analysis, analyze
from .language import load_graph
from .model import Architecture
from .render import render_svg
from .torch_import import import_sequential
from .view import project
from .volumes import _chain, render_volumes


def _load(
    graph: Analysis | Architecture | dict | Path | str,
    input_shape: list[int | str] | None,
) -> Analysis:
    if isinstance(graph, (Path, str)):
        source = Path(graph)
        suffix = source.suffix.lower()
        if suffix not in {".json", ".arch", ".py"}:
            raise ValueError(
                "Build a .json or .arch graph or a .py Sequential. Inspect other sources first."
            )
        limit = 2 if suffix == ".py" else 4
        if not source.is_file() or source.stat().st_size > limit * 1024**2:
            raise ValueError(f"Expected a {suffix} file up to {limit} MiB")
        if suffix == ".py":
            if not input_shape:
                raise ValueError("Python input requires input_shape (CLI --shape B,3,32,32)")
            return analyze(
                import_sequential(source.read_text(encoding="utf-8-sig"), input_shape, source.stem)
            )
        graph = load_graph(source)
    if input_shape is not None:
        raise ValueError("input_shape applies only to Python files. Edit the graph's input nodes.")
    return analyze(graph.graph if isinstance(graph, Analysis) else graph)


def _write(directory: Path, files: dict[str, str]) -> None:
    # Register only paths created by this call. Never recursively delete a destination.
    with ExitStack() as cleanup:
        directory.mkdir(parents=True, exist_ok=False)
        cleanup.callback(directory.rmdir)
        for filename, content in files.items():
            path = directory / filename
            with path.open("x", encoding="utf-8") as file:
                cleanup.callback(path.unlink, missing_ok=True)
                file.write(content)
        cleanup.pop_all()


def build_model(
    graph: Analysis | Architecture | dict | Path | str,
    output: Path | str,
    *,
    input_shape: list[int | str] | None = None,
) -> dict:
    """Create a new bundle directory and return a compact, JSON-ready manifest."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new bundle directory. {output.name!r} already exists.")
    result = _load(graph, input_shape)
    notes = {n.id: n.evidence for n in result.graph.nodes if n.evidence}
    coverage = {"annotated": len(notes), "total": len(result.nodes)}
    report = {
        **result.report(),
        "source": result.graph.source,
        "evidence": {
            **coverage,
            "notes": notes,
            "missing": [key for key in result.nodes if key not in notes],
        },
        "scope": (
            "Graph structure and supported tensor shapes passed validation. Custom operations "
            "use declared shapes. Evidence counts record supplied notes, including assumptions. "
            "Check the actual source for omitted edges, semantics and weights."
        ),
    }
    files = {
        "model.json": result.graph.model_dump_json(indent=2, exclude_defaults=True) + "\n",
        "index.html": render_html(result),
        "overview.svg": render_svg(result),
        "pipeline.svg": render_svg(result, style="pipeline"),
        "report.json": json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    }
    # Keep unsupported projections optional without suppressing rendering errors.
    try:
        _chain(project(result).cards)
    except ValueError:
        pass
    else:
        files["volumes.svg"] = render_volumes(result)

    _write(output, files)
    return {
        "name": result.graph.name,
        "directory": str(output),
        "files": list(files),
        "outputs": {key: list(result.shapes[key]) for key in result.outputs},
        "unchecked": report["unchecked"],
        "evidence": coverage,
    }
