"""Damaged converter output stops the import or keeps its text; it never loops or loses a block."""
from types import SimpleNamespace as Item

import pytest

from kognos.documents import docling_backend as backend
from kognos.documents.errors import DocumentError
from kognos.documents.tree import ParsedBlock, link_by_parent


def ref(name):
    return Item(cref=name) if name else None


def text(name, parent, words, label="text", **extra):
    return Item(self_ref=name, parent=ref(parent), label=label, text=words, children=[], prov=[], **extra)


def document(items, groups=()):
    return Item(groups=list(groups), iterate_items=lambda **_: iter([(item, 0) for item in items]))


def words(block):
    return [block.text, *(w for child in block.children for w in words(child))] if block.text else \
        [w for child in block.children for w in words(child)]


@pytest.mark.parametrize("links", [{"#/g/0": "#/g/0"}, {"#/g/0": "#/g/1", "#/g/1": "#/g/0"}])
def test_groups_that_contain_themselves_are_refused(links):
    groups = [Item(self_ref=name, parent=ref(parent), label="list", children=[]) for name, parent in links.items()]
    with pytest.raises(DocumentError, match="Cyclic"):
        backend.tree_from_document(document([text("#/t/0", "#/g/0", "qualification")], groups), markdown=False)


@pytest.mark.parametrize("nodes", [
    [("a", "a", "one"), ("b", "a", "two")],
    [("a", "b", "one"), ("b", "a", "two")],
    [("a", "c", "one"), ("b", "a", "two"), ("c", "b", "three")],
    [("a", "", "one"), ("a", "", "two"), ("b", "a", "three")],
    [("", "", "one"), ("", "", "two"), ("c", "", "three")],
])
def test_blocks_with_circular_or_repeated_names_all_stay_once(nodes):
    tree = link_by_parent([(name, parent, ParsedBlock(text=body, label="text", level=None, provenance=(), children=()))
                           for name, parent, body in nodes])
    assert sorted(words(tree)) == sorted(body for *_, body in nodes)


def test_the_first_block_with_a_name_is_the_parent():
    def block(body):
        return ParsedBlock(text=body, label="text", level=None, provenance=(), children=())
    tree = link_by_parent([("a", "", block("first")), ("a", "", block("second")), ("b", "a", block("child"))])
    assert [(child.text, [c.text for c in child.children]) for child in tree.children] == [
        ("first", ["child"]), ("second", [])]


def test_a_heading_without_words_is_refused():
    with pytest.raises(DocumentError, match="heading boundary"):
        backend.tree_from_document(document([text("#/t/0", "", "", label="title")]), markdown=False)


@pytest.mark.parametrize("missing", ["page_no", "bbox", "charspan"])
def test_a_pointer_without_page_box_and_span_is_dropped(missing):
    whole = {"page_no": 1, "bbox": Item(l=0, t=0, r=1, b=1), "charspan": (0, 4)}
    item = Item(prov=[Item(**whole), Item(**{**whole, missing: None})])
    assert len(backend._provenance_of(item)) == 1


@pytest.mark.parametrize("suffix, message", [(".pdf", "PDF"), (".rtf", "unsupported document format .rtf"), ("", r"\(none\)")])
def test_other_formats_are_refused_before_conversion(tmp_path, monkeypatch, suffix, message):
    def convert(*args, **kwargs):
        raise AssertionError("converted")
    monkeypatch.setattr(backend, "_load_docling", lambda: (convert, None))
    path = tmp_path / f"x{suffix}"
    path.write_text("text")
    with pytest.raises(DocumentError, match=message):
        backend.convert_path(path)


@pytest.mark.parametrize("result, message", [
    (Item(status=Item(name="SUCCESS"), document=None), "no document"),
    (Item(status=Item(name="PARTIAL_SUCCESS"), document=document([])), "PARTIAL_SUCCESS"),
    (Item(status=None, document=document([])), "None"),
    (Item(status=Item(name=7), document=document([])), "failed"),
])
def test_an_unfinished_conversion_indexes_nothing(tmp_path, monkeypatch, result, message):
    formats = Item(MD="md", HTML="html", DOCX="docx")
    monkeypatch.setattr(backend, "_load_docling",
                        lambda: (lambda **_: Item(convert=lambda _path: result), formats))
    path = tmp_path / "x.md"
    path.write_text("text")
    with pytest.raises(DocumentError, match=message):
        backend.convert_path(path)


def test_a_table_without_words_is_refused():
    cells = Item(table_cells=[Item(text=" "), Item(text="")])
    with pytest.raises(DocumentError, match="no locatable cell text"):
        backend.tree_from_document(document([text("#/t/0", "", "", label="table", data=cells)]), markdown=False)
