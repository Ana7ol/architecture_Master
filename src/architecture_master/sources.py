"""Local evidence for a multimodal agent. No source pixels enter the graph."""

from contextlib import closing
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Lock

import pypdfium2 as pdfium
from PIL import Image, ImageOps

_PDF_LOCK = Lock()  # PDFium calls from different MCP requests must be serialized.
_PREVIEW_SIDE = 1600
_TEXT_LIMIT = 24_000
_LINES_PER_PAGE = 120
_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
_TEXT = {
    ".py",
    ".pyi",
    ".ipynb",
    ".jl",
    ".r",
    ".rs",
    ".js",
    ".ts",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cu",
    ".java",
    ".lua",
    ".json",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
}


def _png(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.info.clear()  # Strip embedded metadata before passing pixels to a client.
    image.save(buf, format="PNG")
    return buf.getvalue()


def _check_page(page: int, total: int) -> str:
    if not 1 <= page <= total:
        raise ValueError(f"Page {page} is outside 1..{total}")
    return f"Page {page}/{total}"


def _pdf(path: Path, page: int, preview: bool) -> tuple[str, bytes | None]:
    try:
        with _PDF_LOCK, closing(pdfium.PdfDocument(path)) as doc:
            header = _check_page(page, len(doc))
            with closing(doc[page - 1]) as sheet:
                with closing(sheet.get_textpage()) as text_page:
                    count = text_page.count_chars()
                    if count > _TEXT_LIMIT:
                        text = text_page.get_text_range(0, _TEXT_LIMIT)
                        text += "\n[Page text truncated]"
                    else:
                        # The bounded API preserves Unicode mathematical symbols.
                        text = text_page.get_text_bounded()
                data = None
                if preview:
                    width, height = sheet.get_size()
                    if not all(isfinite(d) and d >= 1 for d in (width, height)):
                        raise ValueError("Invalid PDF page dimensions")
                    scale = min(2.0, _PREVIEW_SIDE / max(width, height))
                    with closing(sheet.render(scale=scale)) as bitmap:
                        data = _png(bitmap.to_pil())
                return f"{header}\n{text.strip()}", data
    except pdfium.PdfiumError as exc:
        raise ValueError(f"Cannot read PDF: {exc}") from exc


def _image(path: Path, page: int, preview: bool) -> tuple[str, bytes | None]:
    _check_page(page, 1)
    try:
        with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Image exceeds 25 megapixels. Crop the diagram first.")
            label = f"{image.format} image, {image.width} × {image.height} px"
            if not preview:
                return label, None
            image.thumbnail((_PREVIEW_SIDE, _PREVIEW_SIDE), Image.Resampling.LANCZOS)
            oriented = ImageOps.exif_transpose(image)
            return label, _png(oriented.convert("RGBA"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read image: {exc}") from exc


def inspect_source(path: Path, page: int = 1, preview: bool = True) -> tuple[str, bytes | None]:
    """Return text and optionally a bounded PNG for one 1-based page of evidence."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _IMAGES | _TEXT | {".pdf"}:
        raise ValueError("Unsupported file. Choose a PDF, PNG, JPEG, WebP or UTF-8 code file.")
    if not path.is_file():
        raise ValueError(f"Source is not a regular file: {path.name}")
    limit = 2 if suffix in _TEXT else 64
    if path.stat().st_size > limit * 1024**2:
        raise ValueError(f"Source exceeds the {limit} MiB limit")
    if suffix == ".pdf":
        return _pdf(path, page, preview)
    if suffix in _IMAGES:
        return _image(path, page, preview)

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    total = max(1, (len(lines) + _LINES_PER_PAGE - 1) // _LINES_PER_PAGE)
    header = _check_page(page, total)
    start = (page - 1) * _LINES_PER_PAGE
    excerpt = lines[start : start + _LINES_PER_PAGE]
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(excerpt, start + 1))
    if len(numbered) > _TEXT_LIMIT:
        numbered = numbered[:_TEXT_LIMIT] + "\n[Text truncated. Split long lines.]"
    return f"{header}\n{numbered}", None
