"""Section and locator contract transferred from Kognita's test_ingest."""
import pytest

from kognos.documents import DocumentError
from kognos.documents.chunker import chunk
from kognos.documents.docling_backend import tree_from_document
from kognos.documents.tree import BoundingBox, ParsedBlock, Provenance, blocks_to_tree


def _box() -> BoundingBox:
    return BoundingBox(left=1.0, top=2.0, right=30.0, bottom=4.0)


def _prov(page: int, start: int, end: int) -> Provenance:
    return Provenance(page_no=page, bbox=_box(), charspan=(start, end))


def _handbook() -> ParsedBlock:
    return blocks_to_tree(
        [
            ParsedBlock(
                "Public chapter",
                "section_header",
                1,
                provenance=(_prov(1, 0, 20),),
            ),
            ParsedBlock(
                "This chapter is public and explains the review process.",
                "text",
            ),
            ParsedBlock("Steps", "section_header", 2),
            ParsedBlock("An analyst reads the file and writes a note.", "text"),
            ParsedBlock(
                "Restricted annex",
                "section_header",
                1,
                provenance=(_prov(4, 100, 180),),
            ),
            ParsedBlock(
                "Restricted. The client file names ana@example.org.",
                "text",
            ),
            ParsedBlock("Public note", "section_header", 2),
            ParsedBlock("This note is public.", "text"),
        ]
    )


def test_chunk_splits_on_section_boundaries_and_keeps_nested_text_out():
    passages = chunk(_handbook(), document="Handbook")
    by_path = {passage.locator.section_path: passage.text for passage in passages}

    public = by_path[("Public chapter",)]
    steps = by_path[("Public chapter", "Steps")]
    annex = by_path[("Restricted annex",)]
    note = by_path[("Restricted annex", "Public note")]

    assert "review process" in public
    assert "An analyst" not in public
    assert "ana@example.org" not in public
    assert "An analyst" in steps
    assert "ana@example.org" in annex
    assert "This note is public" not in annex
    assert note == "Public note\n\nThis note is public."

    public_locator = next(
        passage.locator
        for passage in passages
        if passage.locator.section_path == ("Public chapter",)
    )
    assert public_locator.document == "Handbook"
    assert public_locator.page == 1
    assert public_locator.charspan is None
    assert public_locator.block_charspan == (0, 20)
    assert public_locator.bbox == (1.0, 2.0, 30.0, 4.0)
    assert "Handbook" in public_locator.as_source_label()
    assert "Public chapter" in public_locator.as_source_label()
    assert "p. 1" in public_locator.as_source_label()
    assert "chars" not in public_locator.as_source_label()

    steps_locator = next(
        passage.locator
        for passage in passages
        if passage.locator.section_path == ("Public chapter", "Steps")
    )
    assert steps_locator.page is None
    assert steps_locator.charspan is None
    assert steps_locator.block_charspan is None
    assert steps_locator.bbox is None


def test_chunk_refuses_an_empty_document_reference():
    with pytest.raises(DocumentError, match="document reference"):
        chunk(_handbook(), document="  ")


def test_tree_from_document_keeps_only_complete_provenance():
    box = type("Box", (), {})()
    for name, value in (("l", 5.0), ("t", 6.0), ("r", 7.0), ("b", 8.0)):
        setattr(box, name, value)

    class Complete:
        page_no = 2
        bbox = box
        charspan = (8, 16)

    class MissingBox:
        page_no = 9
        bbox = None
        charspan = (1, 2)

    class Item:
        def __init__(self, text, label, level=None, prov=()):
            self.text = text
            self.label = type("Label", (), {"value": label})()
            self.level = level
            self.prov = list(prov)

    class Document:
        def __init__(self, items):
            self._items = items

        def iterate_items(self):
            return [(item, 0) for item in self._items]

    root = tree_from_document(
        Document(
            [
                Item("Chapter", "section_header", 1, prov=(Complete(), MissingBox())),
                Item("A paragraph.", "text", prov=(MissingBox(),)),
            ]
        )
    )
    passages = chunk(root, document="Guide")
    assert passages[0].locator.page == 2
    assert passages[0].locator.block_charspan == (8, 16)
    assert passages[0].locator.charspan is None
    assert passages[0].locator.bbox == (5.0, 6.0, 7.0, 8.0)
    assert "A paragraph." in passages[0].text


class _Cref:
    def __init__(self, cref: str) -> None:
        self.cref = cref


def _doc_item(
    text: str,
    label: str,
    *,
    level: int | None = None,
    self_ref: str = "",
    parent: str = "#/body",
):
    """A stand-in for one Docling item. No Docling import."""
    item = type("Item", (), {})()
    item.text = text
    item.label = type("Label", (), {"value": label})()
    item.level = level
    item.prov = []
    item.self_ref = self_ref
    item.parent = _Cref(parent)
    return item


def _document(items: list[object]):
    document = type("Document", (), {})()
    document.iterate_items = lambda: [(item, 0) for item in items]
    return document


def _paths(root) -> dict[tuple[str, ...], str]:
    return {
        passage.locator.section_path: passage.text
        for passage in chunk(root, document="Handbook")
    }


def test_flat_heading_levels_nest_under_the_title():
    """Markdown stores an h2 as section_header level 1, sibling of the title.

    Parent refs all name the body, so nesting has to come from the level.
    Docling's stored level is one below the title; the adapter adds one.
    """
    root = tree_from_document(
        _document(
            [
                _doc_item("Public chapter", "title", self_ref="#/texts/0"),
                _doc_item(
                    "This chapter is public and explains the review process.",
                    "text",
                    self_ref="#/texts/1",
                ),
                _doc_item("Steps", "section_header", level=1, self_ref="#/texts/2"),
                _doc_item(
                    "An analyst reads the file and writes a note.",
                    "text",
                    self_ref="#/texts/3",
                ),
                _doc_item("Restricted annex", "title", self_ref="#/texts/4"),
                _doc_item(
                    "Restricted. The client file names ana@example.org.",
                    "text",
                    self_ref="#/texts/5",
                ),
            ]
        )
    )
    by_path = _paths(root)
    assert "An analyst" not in by_path[("Public chapter",)]
    assert "ana@example.org" not in by_path[("Public chapter",)]
    assert "An analyst" in by_path[("Public chapter", "Steps")]
    assert "ana@example.org" in by_path[("Restricted annex",)]


def test_parent_links_nest_when_the_level_numbers_match():
    """HTML parents an h2 to the h1 and stores both at level 1.

    Level stacking alone would make them siblings. The parent link is what
    puts Steps under the public chapter.
    """
    root = tree_from_document(
        _document(
            [
                _doc_item(
                    "Public chapter", "title", self_ref="#/texts/0", parent="#/body"
                ),
                _doc_item(
                    "This chapter is public and explains the review process.",
                    "text",
                    self_ref="#/texts/1",
                    parent="#/texts/0",
                ),
                _doc_item(
                    "Steps",
                    "title",
                    self_ref="#/texts/2",
                    parent="#/texts/0",
                ),
                _doc_item(
                    "An analyst reads the file and writes a note.",
                    "text",
                    self_ref="#/texts/3",
                    parent="#/texts/2",
                ),
                _doc_item(
                    "Restricted annex",
                    "title",
                    self_ref="#/texts/4",
                    parent="#/body",
                ),
                _doc_item(
                    "Restricted. The client file names ana@example.org.",
                    "text",
                    self_ref="#/texts/5",
                    parent="#/texts/4",
                ),
            ]
        )
    )
    by_path = _paths(root)
    assert "An analyst" not in by_path[("Public chapter",)]
    assert "An analyst" in by_path[("Public chapter", "Steps")]
    assert "ana@example.org" in by_path[("Restricted annex",)]
    assert "ana@example.org" not in by_path[("Public chapter", "Steps")]


def test_a_decoded_entity_or_escape_is_located_in_the_raw_source():
    """``Tom &amp; Jerry`` parses to ``Tom & Jerry``; the span is the raw range."""
    from kognos.documents.tree import ParsedBlock

    for source, raw in (
        ("<h1>Cartoons</h1>\n<p>Tom &amp; Jerry\n   chase</p>", "Tom &amp; Jerry\n   chase"),
        ("# Cartoons\n\nTom \\& Jerry chase \\*daily\\*\n", "Tom \\& Jerry chase \\*daily\\*"),
    ):
        body = "Tom & Jerry chase" if "&amp;" in source else "Tom & Jerry chase *daily*"
        root = ParsedBlock(
            text="",
            label="document",
            children=(
                ParsedBlock(
                    text="Cartoons",
                    label="section_header",
                    level=1,
                    children=(ParsedBlock(text=body, label="text"),),
                ),
            ),
        )
        passages = chunk(root, document="Guide", source=source)
        start, end = passages[0].locator.charspan
        assert source[start:end].endswith(raw)
        assert source[start:end].startswith("Cartoons")


def test_a_passage_absent_from_the_source_is_still_refused():
    from kognos.documents.tree import ParsedBlock

    root = ParsedBlock(
        text="",
        label="document",
        children=(ParsedBlock(text="Not in the file", label="text"),),
    )
    with pytest.raises(DocumentError, match="not found in the source text"):
        chunk(root, document="Guide", source="<p>Something else &amp; more</p>")
