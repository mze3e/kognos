"""Kognos's chunker.

It walks the parsed tree and splits on section boundaries. A section's
passage is its own heading and body, not the text of a nested section.
Nested sections are their own passages, so a restricted annex is not
copied into the public chapter above it.
"""

from __future__ import annotations

import bisect
import html
from html.parser import HTMLParser
import re
from dataclasses import dataclass

from .errors import DocumentError
from kognos.documents.locator import SectionLocator
from kognos.documents.tree import ParsedBlock, is_heading


@dataclass(frozen=True)
class Passage:
    """One section's own text, and the locator that cites it."""

    text: str
    locator: SectionLocator
    level: int | None
    document_context: tuple[str, ...] = ()


def _parts(node: ParsedBlock, *, include_self: bool) -> list[str]:
    parts: list[str] = []
    if include_self and node.text.strip():
        parts.append(node.text.strip())
    for child in node.children:
        if is_heading(child):
            continue
        parts.extend(_parts(child, include_self=True))
    return parts


def _blocks(node: ParsedBlock, *, include_self: bool) -> list[ParsedBlock]:
    found: list[ParsedBlock] = []
    if include_self:
        found.append(node)
    for child in node.children:
        if is_heading(child):
            continue
        found.extend(_blocks(child, include_self=True))
    return found


def _locator(
    document: str,
    path: tuple[str, ...],
    blocks: list[ParsedBlock],
    global_span: tuple[int, int] | None,
) -> SectionLocator:
    """Parser provenance for the opening block, plus the global range."""
    page = None
    bbox = None
    block_charspan = None
    for block in blocks:
        if not block.provenance:
            continue
        provenance = block.provenance[0]
        box = provenance.bbox
        page = provenance.page_no
        block_charspan = provenance.charspan
        bbox = (box.left, box.top, box.right, box.bottom)
        break
    return SectionLocator(
        document=document,
        page=page,
        section_path=path,
        charspan=global_span,
        bbox=bbox,
        block_charspan=block_charspan,
    )


def _markdown_masks(source: str):
    """Mark code and non-content syntax without moving any source offsets."""
    literal = bytearray(len(source))
    syntax = bytearray(len(source))
    fence = None
    offset = 0

    def mark(mask, start, end):
        mask[start:end] = b"\x01" * (end - start)

    for line in source.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        end = offset + len(body)
        marker = re.match(r" {0,3}(`{3,}|~{3,})(.*)$", body)
        if fence:
            if (marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence)
                    and not marker[2].strip()):
                mark(syntax, offset, end)
                fence = None
            else:
                mark(literal, offset, end)
        elif marker and not (marker[1].startswith("`") and "`" in marker[2]):
            fence = marker[1]
            mark(syntax, offset, end)
        else:
            for match in re.finditer(r"(?<![\\`])(`+)(?!`)(.+?)(?<!`)\1(?!`)", body):
                mark(literal, offset + match.start(), offset + match.end())
                mark(syntax, offset + match.start(), offset + match.start(2))
                mark(syntax, offset + match.end(2), offset + match.end())
        offset += len(line)
    if fence:
        raise DocumentError("Unclosed Markdown code fence")
    masked = "".join(" " if literal[i] or syntax[i] else c for i, c in enumerate(source))
    # Reference definitions, blockquote prefixes and tag attributes cannot
    # supply the first occurrence of a quoted passage.
    for match in re.finditer(r"(?m)^ {0,3}(?:\[[^\]\n]+\]:[^\n]*|(?:> *)+)|</?[a-zA-Z][\w:-]*(?:\s+[^<>\n]*)?/?>", masked):
        mark(syntax, *match.span())
    return masked, literal, syntax


class _VisibleHTML(HTMLParser):
    """Collect raw text ranges, excluding attributes, comments and scripts."""

    def __init__(self, source: str, *, markdown: bool = False):
        super().__init__(convert_charrefs=False)
        self.markdown = markdown
        self.references: set[int] = set()
        self.source = source
        self.lines = [0] + [m.end() for m in re.finditer("\n", source)]
        self.ranges: list[tuple[int, int]] = []
        self.images = []
        self.qualifiers = []
        self.qualifier_start = None
        self.headings = []
        self.open_heading = None
        self.tables = 0
        self.hidden = set()
        if markdown:
            source, _, _ = _markdown_masks(source)
            if re.search(r"<(?:h[1-6]|template)(?=[\s/>])", source, re.I):
                raise DocumentError("Embedded HTML boundaries are unsupported in Markdown")
        self.feed(source)
        self.close()
        if self.qualifier_start:
            raise DocumentError("Unclosed document qualifier")
        if self.open_heading:
            raise DocumentError("Unclosed HTML heading")

    def source_offset(self) -> int:
        line, column = self.getpos()
        return self.lines[line - 1] + column

    def _image(self, attrs):
        """Locate the actual alt attribute, never a matching substring in src."""
        tag = self.get_starttag_text()
        pos = 4
        alt = None
        for name, value in attrs:
            match = re.compile(r"""\s+([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?""").match(tag, pos)
            if match is None or match[1].lower() != name:
                raise DocumentError("Ambiguous HTML image attributes")
            pos = match.end()
            if name != "alt":
                continue
            if alt is not None or value is None:
                raise DocumentError("Ambiguous HTML image description")
            group = match.lastindex
            if html.unescape(match[group]) != value:
                raise DocumentError("Ambiguous HTML image description")
            alt = (self.source_offset() + match.start(group), len(match[group]))
        if alt and alt[1]:
            self.ranges.extend([(alt[0], 0), alt, (sum(alt), 0)])
            self.images.append((self.source_offset(), len(tag), dict(attrs)["alt"]))

    def conversion_source(self):
        """Keep descriptions in place instead of Docling's deferred captions."""
        parts = []
        cursor = 0
        for start, length, description in self.images:
            parts.append(self.source[cursor:start])
            if description:
                parts.extend([" <span>", html.escape(description), "</span> "])
            cursor = start + length
        return "".join(parts) + self.source[cursor:]

    def handle_starttag(self, tag, attrs):
        if self.markdown and tag in {"h1", "h2", "h3", "h4", "h5", "h6", "template"}:
            raise DocumentError("Embedded HTML boundaries are unsupported in Markdown")
        attributes = dict(attrs)
        style = re.sub(r"\s+", "", attributes.get("style") or "").lower()
        if tag == "title" and "head" in self.hidden and not self.markdown:
            title = re.match(r"<title\s*>[^<]*</title\s*>", self.source[self.source_offset():], re.I)
            if not title:
                raise DocumentError("Ambiguous metadata title")
            self.images.append((self.source_offset(), title.end(), ""))
        if tag in {"footer", "header"} and not self.hidden and not self.markdown:
            if self.qualifier_start:
                raise DocumentError("Nested document qualifiers")
            self.qualifier_start = (tag, self.source_offset() + len(self.get_starttag_text()))
        empty_icon = tag in {"i", "span"} and self.source.startswith(
            f"</{tag}>", self.source_offset() + len(self.get_starttag_text()))
        style = re.sub(r"(?:^|;)opacity:1(?:\.0+)?(?=;|$)", ";", style)
        if (tag == "noscript" or "hidden" in attributes or "display:none" in style
                or "visibility:hidden" in style or "visibility:collapse" in style
                or ((attributes.get("aria-hidden") or "").strip().lower() == "true" and not empty_icon)
                or "opacity:" in style or "clip:" in style or "clip-path:" in style
                or re.search(r"(?:left|top|text-indent):-", style)):
            raise DocumentError("Cannot certify visible offsets for hidden HTML")
        if tag == "img" and not self.hidden and not self.markdown:
            self._image(attrs)
        if tag == "table":
            self.tables += 1
        if self.tables and tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            raise DocumentError("Headings inside tables cannot be scoped safely")
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and not self.hidden:
            if self.open_heading:
                raise DocumentError("Nested HTML heading")
            self.open_heading = (tag, self.source_offset() + len(self.get_starttag_text()))
        if tag == "template" and tag in self.hidden:
            raise DocumentError("Ambiguous nested HTML templates")
        if tag == "body":
            self.hidden.discard("head")
        if tag in {"script", "style", "head", "template"}:
            self.hidden.add(tag)
        elif tag in {"br", "td", "th", "tr", "p", "div", "li"} and not self.hidden:
            self.ranges.append((self.source_offset(), 0))

    def handle_endtag(self, tag):
        if tag in {"footer", "header"} and not self.hidden and not self.markdown:
            if not self.qualifier_start or self.qualifier_start[0] != tag:
                raise DocumentError("Ambiguous document qualifier")
            self.qualifiers.append((self.qualifier_start[1], self.source_offset()))
            self.qualifier_start = None
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and not self.hidden:
            if not self.open_heading or self.open_heading[0] != tag:
                raise DocumentError("Mismatched HTML heading")
            self.headings.append((self.open_heading[1], self.source_offset()))
            self.open_heading = None
        if tag == "table":
            self.tables = max(0, self.tables - 1)
        if tag in {"script", "style", "head", "template"}:
            self.hidden.discard(tag)

    def handle_data(self, data):
        if not self.hidden:
            self.ranges.append((self.source_offset(), len(data)))

    def handle_entityref(self, name):
        self.references.add(self.source_offset())
        raw = "&" + name
        if self.source.startswith(raw + ";", self.source_offset()):
            raw += ";"
        self.handle_data(raw)

    def handle_charref(self, name):
        self.handle_entityref("#" + name)


def _markdown_ranges(source: str) -> list[tuple[int, int]]:
    """Keep link labels, excluding destinations with balanced parentheses."""
    start = 0
    ranges = []
    for match in re.finditer(r"(?<!\\)\]\(", source):
        if match.start() < start:
            continue
        depth = 1
        index = match.end()
        while depth and index < len(source) and source[index] != "\n":
            if source[index] == "\\":
                index += 2
                continue
            depth += (source[index] == "(") - (source[index] == ")")
            index += 1
        if not depth:
            opening = match.start()
            nesting = 1
            while opening > start and nesting:
                opening -= 1
                nesting += (source[opening] == "]") - (source[opening] == "[")
            if nesting:
                continue
            if opening < start:
                continue
            if opening > start:
                ranges.append((start, opening - start))
            if match.start() > opening + 1:
                ranges.append((opening + 1, match.start() - opening - 1))
            start = index
    ranges.append((start, len(source) - start))
    visible = []
    formatting = re.compile(r"(?<!\\)(\*\*|__|\*|_|~{2}|`)(?=\S)([^\n]+?)(?<!\s)\1")
    def emit(start: int, end: int, depth: int = 0) -> None:
        if depth > 32:
            raise DocumentError("Excessive Markdown nesting")
        for mark in formatting.finditer(source, start, end):
            if mark[1].startswith("_") and (
                    (mark.start() and source[mark.start()-1].isalnum())
                    or (mark.end() < len(source) and source[mark.end()].isalnum())):
                continue
            if mark.start() > start:
                visible.append((start, mark.start() - start))
            if mark.group(1) == "`":
                visible.append((mark.start(2), len(mark.group(2))))
            else:
                emit(mark.start(2), mark.end(2), depth + 1)
            start = mark.end()
        if end > start:
            visible.append((start, end - start))

    for start, size in ranges:
        emit(start, start + size)
    return visible


_ENTITY = re.compile(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
_MD_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")


@dataclass(frozen=True)
class _SourceView:
    """The source with entities and escapes decoded and whitespace folded.

    ``starts[i]`` and ``ends[i]`` are the source offsets that produced
    character ``i`` of ``text``, so a match in ``text`` maps back to an exact
    source range.
    """

    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    @classmethod
    def of(cls, source: str, suffix: str) -> "_SourceView":
        chars: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        is_html = suffix in {".htm", ".html"}
        parser = _VisibleHTML(source) if is_html else None
        ranges = parser.ranges if parser else [(0, len(source))]
        literal = syntax = None
        if suffix in {".md", ".markdown"}:
            masked, literal, syntax = _markdown_masks(source)
            ranges = _markdown_ranges("".join(" " if syntax[i] else c for i, c in enumerate(masked)))
        for index, size in ranges:
            length = min(index + size, len(source))
            if not size and chars and chars[-1] != " ":
                chars.append(" ")
                starts.append(index)
                ends.append(index)
            while index < length:
                if syntax is not None and syntax[index]:
                    index += 1
                    continue
                code = literal is not None and literal[index]
                entity = _ENTITY.match(source, index) if not code and suffix != ".docx" and source[index] == "&" else None
                escape = _MD_ESCAPE.match(source, index) if not code and not is_html and suffix != ".docx" and source[index] == "\\" else None
                if entity is not None:
                    decoded = html.unescape(entity.group(0))
                    end = entity.end()
                elif parser and index in parser.references:
                    decoded = html.unescape(source[index:length])
                    end = length
                elif escape is not None:
                    decoded = escape.group(1)
                    end = escape.end()
                else:
                    decoded = source[index]
                    end = index + 1
                for char in decoded:
                    if char.isspace():
                        if chars and chars[-1] == " ":
                            ends[-1] = end
                            continue
                        char = " "
                    chars.append(char)
                    starts.append(index)
                    ends.append(end)
                index = end
        return cls("".join(chars), tuple(starts), tuple(ends))

    def find(self, needle: str, cursor: int) -> tuple[int, int] | None:
        folded = " ".join(needle.split())
        if not folded:
            return None
        begin = bisect.bisect_left(self.starts, cursor)
        at = self.text.find(folded, begin)
        if at < 0:
            return None
        return self.starts[at], self.ends[at + len(folded) - 1]


def _block_spans(root: ParsedBlock, source: str, suffix: str) -> dict[int, tuple[int, int]]:
    """Locate every block in ``source``, in reading order.

    The search starts after the previous block. A block the source does not
    contain is refused: the span is not guessed, and nothing is indexed.
    """
    spans: dict[int, tuple[int, int]] = {}
    cursor = 0
    expected = _VisibleHTML(source).headings if suffix in {".html", ".htm"} else None
    heading_spans = []
    view = _SourceView.of(source, suffix)

    def walk(node: ParsedBlock) -> None:
        nonlocal cursor
        needle = node.text.strip()
        if needle and node.label != "document":
            if expected is not None and is_heading(node) and len(heading_spans) < len(expected):
                cursor = max(cursor, expected[len(heading_spans)][0])
            span = view.find(needle, cursor)
            if suffix == ".docx":
                at = source.find(needle, cursor)
                if at >= 0 and (span is None or at < span[0]):
                    span = (at, at + len(needle))
            if span is None:
                raise DocumentError(
                    "a passage was not found in the source text; "
                    "ingestion does not invent a character span and indexes nothing"
                )
            if is_heading(node):
                heading_spans.append(span)
            spans[id(node)] = span
            cursor = span[1]
        for child in node.children:
            walk(child)

    walk(root)
    if expected is not None and (len(expected) != len(heading_spans) or any(
            not (left <= start < end <= right)
            for (left, right), (start, end) in zip(expected, heading_spans))):
        raise DocumentError("HTML headings do not match parsed sections")
    return spans


def _global_span(
    blocks: list[ParsedBlock], spans: dict[int, tuple[int, int]]
) -> tuple[int, int] | None:
    found = [spans[id(block)] for block in blocks if id(block) in spans]
    if not found:
        return None
    return min(span[0] for span in found), max(span[1] for span in found)


def chunk(
    root: ParsedBlock, *, document: str, source: str | None = None, suffix: str = ".md"
) -> list[Passage]:
    """Split ``root`` into one passage per section.

    ``document`` is the document reference stored on every locator. An empty
    reference is refused: the chunker does not invent one.

    ``source`` is the text :func:`kognos.documents.locator.source_text` returns.
    When it is given, each passage's ``charspan`` is the document-global
    range covering that passage's own blocks. A block that cannot be found
    is refused.
    """
    reference = document.strip()
    if not reference:
        raise DocumentError(
            "a document reference is required; ingestion does not invent one"
        )
    spans = _block_spans(root, source, suffix) if source is not None else None

    passages: list[Passage] = []

    def emit(node: ParsedBlock, path: tuple[str, ...], level: int | None) -> None:
        include_self = node.label != "document"
        own_blocks = _blocks(node, include_self=include_self)
        parts = _parts(node, include_self=include_self)
        text = "\n\n".join(parts).strip()
        if text:
            global_span = _global_span(own_blocks, spans) if spans is not None else None
            if source is not None and global_span is None:
                raise DocumentError(
                    "a passage was not found in the source text; "
                    "ingestion does not invent a character span and indexes nothing"
                )
            passages.append(
                Passage(
                    text=text,
                    locator=_locator(reference, path, own_blocks, global_span),
                    level=level,
                )
            )
        for child in node.children:
            if is_heading(child):
                emit(child, path + (child.text.strip(),), child.level)

    emit(root, (), None)
    if source is not None and suffix in {".htm", ".html"}:
        # Docling may classify a withdrawal notice as furniture. A missing
        # qualifier can change the meaning or sensitivity of all later text.
        from dataclasses import replace
        view = _SourceView.of(source, suffix)
        visible = view.text
        qualifiers = tuple(visible[bisect.bisect_left(view.starts, a):bisect.bisect_left(view.starts, b)].strip()
                           for a, b in _VisibleHTML(source).qualifiers)
        if qualifiers:
            passages = [replace(p, document_context=qualifiers) for p in passages]
        retained = "".join(p.text for p in passages)
        if "".join(visible.split()) != "".join(retained.split()):
            raise DocumentError("Conversion did not preserve all visible HTML text")
    return passages


__all__ = ["Passage", "chunk"]
