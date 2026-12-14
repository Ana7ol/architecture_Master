"""Architecture Master public API."""

from .build import build_model
from .explorer import render_html
from .graph import Analysis, analyze
from .language import compile_arch, load_graph
from .model import Architecture, Block, Node
from .motion import render_movie
from .pipeline import render_pipeline
from .project import build_project, scan_project
from .render import render, render_svg
from .sources import inspect_source
from .torch_import import import_sequential
from .volumes import render_volumes

__all__ = [
    "Analysis",
    "Architecture",
    "Block",
    "Node",
    "analyze",
    "build_model",
    "build_project",
    "compile_arch",
    "import_sequential",
    "inspect_source",
    "load_graph",
    "render",
    "render_html",
    "render_movie",
    "render_pipeline",
    "render_svg",
    "render_volumes",
    "scan_project",
]
