"""A structural locator for one ingested passage.

``charspan`` is a document-global range into the source text, so a reader
can slice that text and land on the passage. ``block_charspan`` is the
parser's own span for the opening block, kept when the parser reported one.
Nothing here fills a missing page or span with a guess.
"""

from __future__ import annotations

import re
import zipfile
import zlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .errors import DocumentError
from .style import light_background

_TEXT_SUFFIXES = frozenset({".md", ".markdown", ".html", ".htm"})
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class SectionLocator:
    """Where a passage sits in its source document.

    ``charspan`` counts into :func:`source_text`. ``block_charspan`` is the
    parser's ``(start, end)`` pair for one block, into that block's own
    text, and is ``None`` when the parser did not report a complete pointer.
    ``bbox`` is ``(l, t, r, b)`` in the parser's coordinates.
    """

    document: str
    page: int | None
    section_path: tuple[str, ...]
    charspan: tuple[int, int] | None
    bbox: tuple[float, float, float, float] | None
    block_charspan: tuple[int, int] | None = None

    def as_source_label(self) -> str:
        """A readable citation for this passage.

        The character numbers are the document-global range.
        """
        parts = [self.document]
        if self.section_path:
            parts.append(" / ".join(self.section_path))
        if self.page is not None:
            parts.append(f"p. {self.page}")
        if self.charspan is not None:
            start, end = self.charspan
            parts.append(f"chars {start}-{end}")
        return ", ".join(parts)


def source_text(path: Path) -> str:
    """The text a citation's character range is counted in.

    Markdown and HTML are the file, decoded as UTF-8. A DOCX range is into
    the paragraph text of ``word/document.xml`` in reading order, paragraphs
    joined by newlines, because the package is not a character file. A file
    that is not UTF-8, or a docx without that part, is refused.
    """
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _docx_text(path)
    if suffix in _TEXT_SUFFIXES:
        try:
            return path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentError(
                "document is not UTF-8; ingestion does not guess an encoding "
                "and indexes nothing"
            ) from exc
    raise DocumentError(
        "no character coordinate space for "
        f"{suffix or '(none)'}; ingestion indexes nothing"
    )


def _docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            try:
                payload = archive.read("word/document.xml")
            except KeyError as exc:
                raise DocumentError(
                    "docx has no word/document.xml; ingestion does not invent "
                    "a character span and indexes nothing"
                ) from exc
    except (zipfile.BadZipFile, OSError, RuntimeError, EOFError, zlib.error) as exc:
        raise DocumentError("docx could not be read; ingestion indexes nothing") from exc
    try:
        root = ET.fromstring(payload)
    except (ET.ParseError, LookupError, ValueError) as exc:
        raise DocumentError(
            "docx document.xml could not be read; ingestion indexes nothing"
        ) from exc
    controls = {_W + "tab": "\t", _W + "br": "\n", _W + "cr": "\n"}
    paragraphs = [
        "".join((node.text or "") if node.tag == _W + "t" else controls.get(node.tag, "")
                for node in paragraph.iter()
                if node.tag != _W + "br" or node.get(_W + "type") in (None, "textWrapping"))
        for paragraph in root.iter(_W + "p")
    ]
    return "\n".join(paragraphs)


def _docx_part(archive: zipfile.ZipFile, name: str) -> ET.Element:
    try:
        return ET.fromstring(archive.read(name))
    except (ET.ParseError, LookupError, ValueError) as exc:
        raise DocumentError(f"docx {name} could not be read; ingestion indexes nothing") from exc


def _is_on(node: ET.Element) -> bool:
    return (node.get(_W + "val") or "true").lower() not in {"false", "0", "off"}


def docx_context(path: Path) -> tuple[str, ...]:
    """Text that describes the whole document: its title, headers, footers and notes.

    None of it has a position in :func:`source_text`, so it is returned as
    context and not dropped: a handling mark usually stands in a header.
    Text that Word would not show is refused, because :func:`source_text`
    would cite it as visible.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            body = _docx_part(archive, "word/document.xml")
            styles = _docx_part(archive, "word/styles.xml") if "word/styles.xml" in names else ET.Element("none")
            parts = [_docx_part(archive, name) for name in sorted(names) if re.fullmatch(
                r"word/(?:header|footer)\d*\.xml|word/(?:footnotes|endnotes|comments)\.xml", name)]
            core = _docx_part(archive, "docProps/core.xml") if "docProps/core.xml" in names else ET.Element("none")
    except (zipfile.BadZipFile, OSError, RuntimeError, EOFError, zlib.error) as exc:
        raise DocumentError("docx could not be read; ingestion indexes nothing") from exc
    _refuse_hidden_word_text(body, styles)
    found = [node.text or "" for node in core
             if node.tag.rpartition("}")[2] in {"title", "subject", "keywords", "category", "description"}]
    for part in parts:
        _refuse_hidden_word_text(part, styles)
        found.append(" ".join("".join(node.text or "" for node in paragraph.iter(_W + "t"))
                              for paragraph in part.iter(_W + "p")))
    return tuple(dict.fromkeys(text for text in (" ".join(item.split()) for item in found) if text))


def _refuse_hidden_word_text(body: ET.Element, styles: ET.Element) -> None:
    _conditional = _W + "tblStylePr"

    def own_descendants(element: ET.Element):
        """``element``'s descendants, not reaching into a nested conditional
        table-style region, which judges its own color against its own fill."""
        for child in element:
            if child.tag == _conditional:
                continue
            yield child
            yield from own_descendants(child)

    def hides(properties: ET.Element) -> bool:
        # A light text color is only unreadable without a dark fill behind
        # it in the same style or conditional region, such as a table
        # style's white-on-dark header row.
        fill = None
        for node in own_descendants(properties):
            if node.tag == _W + "shd":
                value = (node.get(_W + "fill") or "").lower()
                if value and value != "auto":
                    fill = value
        dark_fill = fill is not None and not light_background("#" + fill)
        for node in own_descendants(properties):
            if node.tag in {_W + "vanish", _W + "specVanish"} and _is_on(node):
                return True
            if node.tag == _W + "sz" and (node.get(_W + "val") or "").isdigit() and int(node.get(_W + "val")) < 8:
                return True
            if node.tag == _W + "color" and not dark_fill and light_background(
                    "#" + (node.get(_W + "val") or "").lower()):
                return True
        return any(hides(region) for region in properties.findall(_conditional))

    defaults = styles.find(_W + "docDefaults")
    if defaults is not None and hides(defaults):
        raise DocumentError("Word document defaults hide text; cannot be cited as visible")
    hidden = {style.get(_W + "styleId") for style in styles.iter(_W + "style") if hides(style)}
    based = {style.get(_W + "styleId"): base.get(_W + "val")
             for style in styles.iter(_W + "style") if (base := style.find(_W + "basedOn")) is not None}
    for _ in based:
        inherited = {name for name, base in based.items() if base in hidden} - hidden
        if not inherited:
            break
        hidden |= inherited
    for node in body.iter():
        if node.tag == _W + "rPr" and hides(node) or (
                node.tag in {_W + "pStyle", _W + "rStyle", _W + "tblStyle"} and node.get(_W + "val") in hidden):
            raise DocumentError("Word text marked as hidden cannot be cited as visible")
        if node.tag == _W + "sz" and (node.get(_W + "val") or "").isdigit() and int(node.get(_W + "val")) < 8:
            raise DocumentError("Word text too small to read cannot be cited as visible")
        if node.tag == _W + "color" and light_background("#" + (node.get(_W + "val") or "").lower()):
            raise DocumentError("Word text in a background color cannot be cited as visible")


__all__ = ["SectionLocator", "docx_context", "source_text"]
