"""Regression tests for CodeRabbit CR2 follow-ups on kognos (PR #22).

Finding 6 (guard the optional python-docx import in the four DOCX tests)
lives in test_coderabbit_pr20_fixes.py, where those tests are defined.
"""
import time

import pytest

from kognos.documents import DocumentError
from kognos.documents.chunker import _markdown_masks, _SourceView, _VisibleHTML
from kognos.documents.locator import docx_context


@pytest.mark.parametrize("size", [2_000, 4_000, 8_000])
def test_unclosed_comment_openers_do_not_rescan_quadratically(size):
    # Each "<!--" with no closing "-->" used to rescan to the end of the
    # string for every opener via a lazy regex. It must raise as soon as
    # the first opener's closer is missing, scaling linearly with size.
    source = "<!--" * size
    start = time.monotonic()
    with pytest.raises(DocumentError, match="Unclosed HTML comment"):
        _markdown_masks(source)
    assert time.monotonic() - start < 1.0


def test_indented_list_continuation_with_hidden_html_is_refused():
    # A 4-space line after a blank line can be a list item's own paragraph
    # text, not an indented code block. Treating it as code would let
    # hidden HTML inside it bypass the visibility check entirely.
    source = "- item\n\n    <span hidden>Target</span>\n\nTarget\n"
    masked, _, _ = _markdown_masks(source)
    assert "<span hidden>" in masked
    with pytest.raises(DocumentError, match="hidden HTML"):
        _VisibleHTML(source, markdown=True)


def test_indented_list_continuation_keeps_its_markdown_formatting():
    # The same list-paragraph text must not be masked as literal code,
    # which would otherwise keep its raw "**bold**" markers instead of
    # letting them resolve to the rendered "bold" text.
    source = "- item\n\n    A **bold** word\n"
    masked, _, _ = _markdown_masks(source)
    assert "**bold**" in masked
    view = _SourceView.of(source, ".md")
    assert "A bold word" in view.text


def test_indented_code_block_without_a_list_is_still_literal():
    # An indented block with no preceding list item keeps the plain
    # 4-space rule, unaffected by the list-aware threshold.
    masked, _, _ = _markdown_masks("# Guide\n\n    <h1>Example</h1>\n")
    assert "<h1>" not in masked


def test_comment_closed_on_an_indented_continuation_line_is_accepted():
    # The closing "-->" sits on a line that, in isolation, looks like an
    # indented code block (blank line then 4 spaces). It is still inside
    # an open comment and must not be blanked out before the scan for the
    # closer runs, or a genuinely closed comment is rejected as unclosed.
    source = "<!--\n\n    -->\n\nTarget\n"
    masked, _, _ = _markdown_masks(source)  # does not raise
    assert masked.strip() == "Target"


@pytest.mark.parametrize("source", [
    r"\<!-- Target",
    '<span title="<!--">Target</span>',
    "<script-thing>Target</script-thing>",
])
def test_opener_check_ignores_escapes_quotes_and_non_script_tags(source):
    # A Markdown escape, a quoted HTML attribute value and a tag name that
    # merely starts with "script" must not be mistaken for a real
    # comment/script/style opener.
    _markdown_masks(source)  # does not raise


def test_opener_check_still_rejects_a_real_unclosed_script_tag():
    with pytest.raises(DocumentError, match="Unclosed HTML comment"):
        _markdown_masks("<script>Target")


def test_white_text_on_dark_table_header_is_accepted(tmp_path):
    pytest.importorskip("docx")
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    document = Document()
    document.add_heading("A", level=1)
    document.add_paragraph("visible")
    style = parse_xml(
        f'<w:style {nsdecls("w")} w:type="table" w:styleId="ColorfulHeader">'
        '<w:tblStylePr w:type="firstRow">'
        '<w:rPr><w:color w:val="FFFFFF"/></w:rPr>'
        '<w:tcPr><w:shd w:fill="4F81BD"/></w:tcPr>'
        '</w:tblStylePr>'
        '</w:style>'
    )
    document.styles.element.append(style)
    table = document.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Header"
    table._tbl.tblPr.append(parse_xml(f'<w:tblStyle {nsdecls("w")} w:val="ColorfulHeader"/>'))
    path = tmp_path / "table-header.docx"
    document.save(path)
    docx_context(path)  # does not raise


def test_white_text_on_no_fill_table_style_is_still_refused(tmp_path):
    pytest.importorskip("docx")
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    document = Document()
    document.add_heading("A", level=1)
    document.add_paragraph("visible")
    style = parse_xml(
        f'<w:style {nsdecls("w")} w:type="table" w:styleId="QuietHeader">'
        '<w:tblStylePr w:type="firstRow">'
        '<w:rPr><w:color w:val="FFFFFF"/></w:rPr>'
        '</w:tblStylePr>'
        '</w:style>'
    )
    document.styles.element.append(style)
    table = document.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Header"
    table._tbl.tblPr.append(parse_xml(f'<w:tblStyle {nsdecls("w")} w:val="QuietHeader"/>'))
    path = tmp_path / "table-header-no-fill.docx"
    document.save(path)
    with pytest.raises(DocumentError, match="Word text"):
        docx_context(path)
