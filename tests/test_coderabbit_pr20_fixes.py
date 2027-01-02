"""Regression tests for CodeRabbit PR #20 follow-ups on kognos.

Findings 6, 7 (style.py allowlist and rem floor) live in
test_document_visibility.py's HIDING/READABLE lists; finding 9
(ontology number parsing) lives in test_numeric_front_matter.py.
"""
import time

import pytest

from kognos.documents import DocumentError, parse_document
from kognos.documents.chunker import _SourceView, _VisibleHTML, _markdown_masks, _markdown_ranges, _paren_match
from kognos.documents.locator import docx_context
from kognos.ontology import validate_relation


def test_preflight_numeric_reference_overflow_is_a_document_error(tmp_path):
    # A numeric character reference with thousands of digits makes
    # html.unescape() raise ValueError via CPython's integer-string-
    # conversion limit. Preflight must normalize that into a DocumentError,
    # not let it escape raw.
    path = tmp_path / "huge.html"
    path.write_text(f'<img alt="&#{"9" * 5000};">')
    with pytest.raises(DocumentError):
        parse_document(path)


def test_indented_code_block_hides_its_html_like_text():
    # A 4-space indented line is a code block; its text must not be
    # checked as embedded HTML, matching fenced and inline code.
    masked, _, _ = _markdown_masks("# Guide\n\n    <h1>Example</h1>\n")
    assert "<h1>" not in masked
    _VisibleHTML("# Guide\n\n    <h1>Example</h1>\n", markdown=True)  # does not raise


def test_indented_code_does_not_start_mid_paragraph():
    # Indentation that merely continues a paragraph (no preceding blank
    # line, no open code block) is not a code block.
    masked, _, _ = _markdown_masks("Paragraph text\n    more text continues\n")
    assert "more text continues" in masked


@pytest.mark.parametrize("size", [2_000, 4_000, 8_000])
def test_unmatched_link_candidates_do_not_rescan_quadratically(size):
    # Each "](" with no closing ")" used to rescan to end of line, making
    # "](" * n take O(n^2). It must now scale roughly linearly with n.
    source = "](" * size
    start = time.monotonic()
    _markdown_ranges(source)
    assert time.monotonic() - start < 1.0


def test_paren_match_reuses_a_single_forward_pass():
    closes = _paren_match("](a(b)c)d")
    # The "(" right after "](" is at index 1; its balancing ")" is at index 7.
    assert closes[1] == 8


def test_markdown_citation_cannot_resolve_inside_a_hidden_comment():
    # Docling's HTML backend drops comment text; the source view used for
    # citation must exclude it too, so the first real match is the visible
    # occurrence, not the one hidden inside the comment.
    source = "# Title\n\n<!-- Target -->\n\nTarget\n"
    view = _SourceView.of(source, ".md")
    span = view.find("Target", 0)
    visible = source.rindex("Target")
    assert span == (visible, visible + len("Target"))


def test_markdown_citation_cannot_resolve_inside_script_or_style_content():
    for wrapper in ("script", "style"):
        source = f"# Title\n\n<{wrapper}>Target</{wrapper}>\n\nTarget\n"
        view = _SourceView.of(source, ".md")
        span = view.find("Target", 0)
        assert source[slice(*span)] == "Target"
        assert span[0] > source.index(f"</{wrapper}>")


def test_unterminated_markdown_comment_is_refused():
    with pytest.raises(DocumentError, match="Unclosed HTML comment"):
        _markdown_masks("# Title\n\n<!-- never closed\n\nText\n")


def _word(path, edit=lambda document: None):
    from docx import Document
    document = Document()
    document.add_heading("A", level=1)
    document.add_paragraph("visible")
    edit(document)
    document.save(path)
    return path


def test_hidden_word_style_size_and_color_are_refused(tmp_path):
    pytest.importorskip("docx")
    from docx.enum.style import WD_STYLE_TYPE
    from docx.shared import Pt

    def edit(document):
        style = document.styles.add_style("Quiet", WD_STYLE_TYPE.CHARACTER)
        style.font.size = Pt(1)
        document.add_paragraph().add_run("secret").style = style

    path = _word(tmp_path / "small-style.docx", edit)
    with pytest.raises(DocumentError, match="Word text"):
        docx_context(path)


def test_hidden_word_style_color_is_refused(tmp_path):
    pytest.importorskip("docx")
    from docx.enum.style import WD_STYLE_TYPE
    from docx.shared import RGBColor

    def edit(document):
        style = document.styles.add_style("Quiet", WD_STYLE_TYPE.CHARACTER)
        style.font.color.rgb = RGBColor(255, 255, 255)
        document.add_paragraph().add_run("secret").style = style

    path = _word(tmp_path / "white-style.docx", edit)
    with pytest.raises(DocumentError, match="Word text"):
        docx_context(path)


def test_hidden_word_style_propagates_through_based_on(tmp_path):
    pytest.importorskip("docx")
    from docx.enum.style import WD_STYLE_TYPE
    from docx.shared import Pt

    def edit(document):
        base = document.styles.add_style("Base", WD_STYLE_TYPE.CHARACTER)
        base.font.size = Pt(1)
        child = document.styles.add_style("Child", WD_STYLE_TYPE.CHARACTER)
        child.base_style = base
        document.add_paragraph().add_run("secret").style = child

    path = _word(tmp_path / "based-style.docx", edit)
    with pytest.raises(DocumentError, match="Word text"):
        docx_context(path)


def test_hidden_word_doc_defaults_are_refused(tmp_path):
    pytest.importorskip("docx")
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    def edit(document):
        defaults = parse_xml(
            f'<w:docDefaults {nsdecls("w")}><w:rPrDefault><w:rPr>'
            '<w:color w:val="FFFFFF"/></w:rPr></w:rPrDefault></w:docDefaults>'
        )
        document.styles.element.insert(0, defaults)
        document.add_paragraph().add_run("secret")

    path = _word(tmp_path / "doc-defaults.docx", edit)
    with pytest.raises(DocumentError, match="defaults"):
        docx_context(path)


def test_relation_with_non_string_endpoint_class_is_a_violation_not_a_crash():
    # An unhashable ontology_class (e.g. a list) used to raise TypeError
    # from `not in pack._types` instead of recording a violation.
    entities = {
        "a": {"ontology_class": [], "properties": {}},
        "b": {"ontology_class": "Advisor", "properties": {}},
    }
    relation = {"type": "advises", "source": "a", "target": "b"}
    report = validate_relation(relation, entities, "kognita-pwm-ontology")
    assert not report.conforms
    assert any(v.property_path == "relation.target" for v in report.violations)
