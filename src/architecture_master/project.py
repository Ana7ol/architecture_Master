"""Discover model entry points in a project without importing its dependencies."""

import ast
import os
import tomllib
from pathlib import Path

from pydantic import TypeAdapter

from .build import build_model
from .model import Shape, StrictModel
from .torch_import import import_sequential

_SKIP = {
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "outputs",
    "__pycache__",
    "site-packages",
    "vendor",
}
_MAX_FILES = 1500
_MAX_BYTES = 48 * 1024**2


class ProjectModel(StrictModel):
    entry: str | None = None
    input_shape: Shape | None = None
    output: str = "outputs/model"


def _root(directory: Path | str) -> Path:
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project directory required")
    return root


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if (
        Path(relative).is_absolute()
        or not path.is_relative_to(root)
        or any(part.startswith(".") for part in path.relative_to(root).parts)
    ):
        raise ValueError("choose a non-hidden path within the project")
    return path


def _config(root: Path) -> ProjectModel:
    path = _inside(root, "architecture.toml")
    if not path.exists():
        return ProjectModel()
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("expected an architecture.toml up to 64 KiB")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"model"}:
        raise ValueError("architecture.toml needs one [model] section")
    return ProjectModel.model_validate(data["model"])


def _entries(path: str, tree: ast.Module):
    aliases = {"nn": "torch.nn"}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                target = (
                    f"{node.module}.{item.name}" if isinstance(node, ast.ImportFrom) else item.name
                )
                if isinstance(node, ast.ImportFrom) or item.asname:
                    aliases[item.asname or item.name] = target

    def symbol(expr):
        if isinstance(expr, ast.Name):
            return aliases.get(expr.id, expr.id)
        if isinstance(expr, ast.Attribute):
            return f"{symbol(expr.value)}.{expr.attr}"
        return ""

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [symbol(b) for b in node.bases]
            if "torch.nn.Module" in bases:
                yield {"entry": f"{path}:{node.name}", "line": node.lineno, "kind": "module"}
            elif any(base.endswith((".Model", ".Module", ".LightningModule")) for base in bases):
                yield {"entry": f"{path}:{node.name}", "line": node.lineno, "kind": "inspect"}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
            target = symbol(node.value.func)
            if target.endswith(".Sequential"):
                kind = "sequential" if target == "torch.nn.Sequential" else "inspect"
                yield {"entry": path, "line": node.lineno, "kind": kind}


def scan_project(directory: str | Path = ".") -> dict:
    """List candidate entry points and line numbers. Never follow directory symlinks."""
    root = _root(directory)
    config = _config(root)
    candidates, skipped = [], []
    count = size = 0
    truncated = False
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".") and d not in _SKIP and not (Path(folder) / d).is_symlink()
        )
        for name in sorted(names):
            if not name.endswith(".py") or name.startswith("."):
                continue
            path = Path(folder) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or not path.is_file():
                continue
            try:
                length = path.stat().st_size
                if length > 2 * 1024**2:
                    skipped.append(relative)
                    continue
                if count >= _MAX_FILES or size + length > _MAX_BYTES or len(candidates) >= 250:
                    truncated = True
                    break
                count += 1
                size += length
                tree = ast.parse(path.read_bytes(), filename=relative)
                candidates.extend(_entries(relative, tree))
            except (OSError, SyntaxError, RecursionError, ValueError):
                skipped.append(relative)
        if truncated:
            break
    return {
        "configured": config.entry,
        "candidates": candidates[:250],
        "files_scanned": count,
        "skipped": skipped[:30],
        "truncated": truncated or len(candidates) > 250,
    }


def build_project(
    directory: str | Path = ".",
    output: str | Path | None = None,
    *,
    entry: str | None = None,
    input_shape: list[int | str] | None = None,
) -> dict:
    """Resolve explicit overrides, architecture.toml, or a single unambiguous entry."""
    root = _root(directory)
    config = _config(root)
    target = entry or config.entry
    if not target:
        scan = scan_project(root)
        options = [c["entry"] for c in scan["candidates"] if c["kind"] != "inspect"]
        if len(options) != 1 or scan["truncated"]:
            raise ValueError(
                "run archmaster scan and specify --entry path.py:Class, a literal Sequential .py file, or a graph .json or .arch"
            )
        target = options[0]

    name, sep, class_name = target.partition(":")
    path = _inside(root, name)
    destination = Path(output) if output is not None else _inside(root, config.output)
    shape = input_shape if input_shape is not None else config.input_shape
    if path.suffix in {".json", ".arch"} and not sep:
        return build_model(path, destination, input_shape=shape)
    if path.suffix != ".py" or not path.is_file() or path.stat().st_size > 2097152:
        raise ValueError("entry must be a .json or .arch graph or a Python file up to 2 MiB")
    if not shape:
        raise ValueError("specify --shape or input_shape in architecture.toml")
    shape = TypeAdapter(Shape).validate_python(shape, strict=True)
    text = path.read_text(encoding="utf-8-sig")
    if sep:
        from .forward import import_module

        graph = import_module(text, class_name, shape, filename=name)
    else:
        graph = import_sequential(text, shape, path.stem)
        for node in graph["nodes"]:
            node["evidence"] = f"{name} · " + node.get("evidence", "Input shape supplied by caller")
    graph["source"] = target
    return build_model(graph, destination)
