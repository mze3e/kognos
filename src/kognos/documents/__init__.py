"""Extract source-located passages for review without publishing to a vault."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .chunker import Passage, chunk
from .errors import ConfigError, DocumentError
from .locator import SectionLocator, docx_context, source_text


def parse_document(source: Path | str, *, document: str | None = None) -> list[Passage]:
    """Read one local document. Return no partial output on conversion failure."""
    from .docling_backend import convert_path

    path = Path(source)
    reference = (path.name if document is None else document).strip()
    if not reference or not path.is_file():
        raise DocumentError("An existing file and a document reference are required")
    # Docling and the character locator must see exactly the same input.
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / ("input" + path.suffix.lower())
        snapshot.write_bytes(path.read_bytes())
        try:
            text = source_text(snapshot)
            if snapshot.suffix in {".md", ".markdown", ".htm", ".html"}:
                from .chunker import _VisibleHTML
                view = _VisibleHTML(text, markdown=snapshot.suffix in {".md", ".markdown"})
                if view.images:
                    snapshot.write_bytes(view.conversion_source().encode("utf-8"))
            root = convert_path(snapshot)
            passages = chunk(root, document=reference, source=text, suffix=snapshot.suffix)
            if snapshot.suffix == ".docx" and (context := docx_context(snapshot)):
                passages = [replace(item, document_context=context) for item in passages]
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError("Document could not be parsed") from exc
    if not passages:
        raise DocumentError("No passages could be located in the source")
    return passages


__all__ = ["ConfigError", "DocumentError", "Passage", "SectionLocator", "parse_document", "source_text"]
