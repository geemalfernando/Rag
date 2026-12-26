"""Turn files on disk into plain text."""

from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


class UnreadableDocument(ValueError):
    """The file has a supported type but its content can not be read."""


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        return pdf_text(path)
    raise ValueError(f"Unsupported file type: {path}")


def pdf_text(source: Path | BinaryIO) -> str:
    # pypdf raises many different errors for damaged files, not only its own, so all of them become one.
    try:
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(source).pages)
    except Exception as exc:
        raise UnreadableDocument(f"This PDF can not be read ({type(exc).__name__}). It may be damaged or locked.") from exc


def find_documents(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if is_supported(root) else []
    return sorted(p for p in root.rglob("*") if p.is_file() and is_supported(p) and not p.name.startswith("."))
