"""The document extra parses source sections without authorizing storage."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kognos.cli import main
from kognos.documents import DocumentError, parse_document, source_text
from kognos.documents.docling_backend import require_success


def test_import_is_light():
    subprocess.run([sys.executable, "-c",
                    "import sys, kognos.documents; assert not {'docling', 'torch', 'kognita'} & sys.modules.keys()"],
                   check=True)


@pytest.mark.parametrize("status", ["PARTIAL_SUCCESS", "FAILURE", None])
def test_partial_conversion_refused(status):
    with pytest.raises(DocumentError):
        require_success(SimpleNamespace(status=status))


@pytest.mark.parametrize("filename", ["bad.docx", "bad.pdf", "bad.html"])
def test_unreadable_document_produces_no_output(tmp_path, capsys, filename):
    source = tmp_path / filename
    source.write_bytes(b"\xff")
    assert main(["parse-document", str(source)]) == 1
    assert not capsys.readouterr().out


@pytest.mark.parametrize("suffix", [".html", ".docx", ".md"])
def test_local_document_cli(tmp_path, capsys, suffix):
    pytest.importorskip("docling")
    path = tmp_path / ("report" + suffix)
    if suffix == ".html":
        path.write_text("<html><body><h1>Policies</h1><p>Read first</p><h2>Annex</h2><p>Private detail</p></body></html>")
    elif suffix == ".md":
        path.write_text("# Policies\n\nRead first\n\n## Annex\n\nPrivate detail\n")
    else:
        from docx import Document
        doc = Document()
        doc.add_heading("Policies", level=1)
        doc.add_paragraph("Read first")
        doc.add_heading("Annex", level=2)
        doc.add_paragraph("Private detail")
        doc.save(path)
    assert main(["parse-document", str(path), "--document", "Manual"]) == 0
    passages = json.loads(capsys.readouterr().out)
    assert len(passages) == 2
    assert "Private detail" not in passages[0]["text"]
    for passage, expected in zip(passages, ("Read first", "Private detail"), strict=True):
        locator = passage["locator"]
        assert locator["document"] == "Manual"
        begin, end = locator["charspan"]
        assert expected in source_text(path)[begin:end]
        assert expected in passage["text"]
    assert list(tmp_path.iterdir()) == [path]


def test_missing_extra_names_install_command(tmp_path, monkeypatch):
    source = tmp_path / "report.html"
    source.write_text("<p>Example</p>")
    monkeypatch.setitem(sys.modules, "docling.datamodel.base_models", None)
    with pytest.raises(DocumentError, match=r"kognos\[docling\]"):
        parse_document(source)


def test_html_visible_offsets(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "offsets.html"
    source = ('<h1 title="Use caution today">Use <em>caution</em> today</h1>'
              '<p>Tom &amp; Jerry</p><h1>Again</h1><p>Tom & Jerry</p>')
    path.write_text(source)
    first, second = parse_document(path)
    assert source[slice(*first.locator.charspan)] == "Use <em>caution</em> today</h1><p>Tom &amp; Jerry"
    assert source[slice(*second.locator.charspan)].endswith("Tom & Jerry")


def test_nested_list_and_table(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "table.html"
    path.write_text("<h1>Parent</h1><h2>Child</h2><ul><li>Nested</li></ul>"
                    "<table><tr><th>State</th></tr><tr><td>Active</td></tr></table>")
    child = parse_document(path)[-1]
    assert child.locator.section_path == ("Parent", "Child")
    assert all(word in child.text for word in ("Nested", "State", "Active"))


def test_word_controls_and_heading(tmp_path):
    pytest.importorskip("docling")
    from docx import Document
    from kognos.documents.docling_backend import convert_path
    path = tmp_path / "word.docx"
    doc = Document()
    doc.add_heading("Heading", level=1)
    doc.add_paragraph("Alpha\tBeta\nGamma")
    doc.save(path)
    assert convert_path(path).children[0].level == 1
    assert source_text(path) == "Heading\nAlpha\tBeta\nGamma"
    assert parse_document(path)[0].locator.charspan == (0, len(source_text(path)))


def test_implicit_head_end_and_formatted_table(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "formatted.html"
    path.write_text('<head><meta charset="utf-8"><body><h1>Guide</h1>'
                    '<table><tr><th>State</th><td><b>Active</b></td></tr></table>')
    passage, = parse_document(path)
    assert passage.text.count("Active") == 1
    assert "State" in passage.text
    assert passage.locator.section_path == ("Guide",)


def test_markdown_table_reports_unsupported_format(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "grid.md"
    path.write_text("# States\n\n| Name | Status |\n| --- | --- |\n| Test | Active |\n")
    with pytest.raises(DocumentError, match="Markdown tables"):
        parse_document(path)


def test_word_page_and_column_breaks(tmp_path):
    pytest.importorskip("docling")
    from docx import Document
    from docx.enum.text import WD_BREAK
    path = tmp_path / "breaks.docx"
    doc = Document()
    run = doc.add_paragraph().add_run("Alpha")
    run.add_break(WD_BREAK.PAGE)
    run.add_text("Beta")
    run.add_break(WD_BREAK.COLUMN)
    run.add_text("Gamma")
    run.add_break()
    run.add_text("Delta")
    doc.save(path)
    assert source_text(path) == "AlphaBetaGamma\nDelta"
    assert parse_document(path)[0].locator.charspan == (0, len(source_text(path)))


def test_inline_heading_is_a_section_boundary(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "sections.md"
    path.write_text("# Public\n\nVisible\n\n## Restricted **annex**\n\nSecret\n")
    public, restricted = parse_document(path)
    assert "Secret" not in public.text
    assert restricted.locator.section_path == ("Public", "Restricted annex")
    assert "Secret" in restricted.text


@pytest.mark.parametrize(("suffix", "source"), [
    (".md", "# [Guide](Guide)\n\nGuide"),
    (".html", "<h1>Guide</h1><p>Copyright &copy today</p>"),
])
def test_visible_text_end(tmp_path, suffix, source):
    pytest.importorskip("docling")
    path = tmp_path / ("guide" + suffix)
    path.write_text(source)
    passage, = parse_document(path)
    assert passage.locator.charspan[1] == len(source.removesuffix("</p>"))


@pytest.mark.parametrize("suffix", [".md", ".html"])
def test_crlf_coordinates_are_raw(tmp_path, suffix):
    pytest.importorskip("docling")
    path = tmp_path / ("cap" + suffix)
    raw = ("<p>filler</p>\r\n" * 40 + "<h2>Cap</h2>\r\n<p>SGD 500</p>"
           if suffix == ".html" else "filler\r\n\r\n" * 40 + "## Cap\r\n\r\nSGD 500")
    path.write_bytes(raw.encode())
    passage = parse_document(path)[-1]
    assert source_text(path) == raw
    assert raw[slice(*passage.locator.charspan)] == raw[raw.index("Cap"):].removesuffix("</p>")


def test_table_heading_refused(tmp_path):
    path = tmp_path / "nested.html"
    path.write_text("<h1>Public</h1><table><tr><td><h2>Restricted annex</h2><p>secret</p></td></tr></table>")
    with pytest.raises(DocumentError, match="inside tables"):
        parse_document(path)


def test_template_does_not_supply_coordinates(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "template.html"
    raw = "<template>Visible</template><h1>Visible</h1><p>Body</p>"
    path.write_text(raw)
    assert parse_document(path)[0].locator.charspan[0] == raw.rindex("Visible")


@pytest.mark.parametrize(("heading", "visible"), [
    ("Go [home](https://example.org) today", "Go home today"),
    ("A **bold and *italic* word**", "A bold and italic word"),
])
def test_nested_markdown_heading_text(tmp_path, heading, visible):
    pytest.importorskip("docling")
    path = tmp_path / "head.md"
    path.write_text(f"# First\n\nText\n\n## {heading}\n\nDetail")
    first, second = parse_document(path)
    assert "Detail" not in first.text
    assert second.locator.section_path == ("First", visible)
    assert second.locator.charspan[1] == len(path.read_bytes())


def test_unknown_word_encoding_is_a_document_error(tmp_path):
    import zipfile
    path = tmp_path / "bad-encoding.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", '<?xml version="1.0" encoding="unknown-encoding"?><a/>')
    with pytest.raises(DocumentError):
        source_text(path)


@pytest.mark.parametrize("wrapper", ["ul><li", "details", "dl><dd"])
@pytest.mark.parametrize("suffix", [".html", ".md"])
def test_container_cannot_swallow_section(tmp_path, wrapper, suffix):
    pytest.importorskip("docling")
    path = tmp_path / ("scope" + suffix)
    end = "".join(f"</{tag}>" for tag in reversed(wrapper.split("><")))
    source = f"<h1>Public</h1><{wrapper}><h2>Restricted</h2><p>secret</p>{end}"
    path.write_text(source)
    try:
        passages = parse_document(path)
    except DocumentError as exc:
        assert "HTML" in str(exc) or "span" in str(exc)
        return
    public, restricted = passages
    assert "secret" not in public.text
    assert restricted.locator.section_path[-1] == "Restricted"
    assert source[slice(*restricted.locator.charspan)] == "Restricted</h2><p>secret"


@pytest.mark.parametrize("hidden", ["<noscript>Copy</noscript>", "<p hidden>Copy</p>",
                                    '<p style="display: none">Copy</p>'])
def test_hidden_copy_cannot_supply_citation(tmp_path, hidden):
    path = tmp_path / "hidden.html"
    path.write_text(hidden + "<p>Copy</p>")
    with pytest.raises(DocumentError, match="hidden HTML"):
        parse_document(path)


def test_markdown_comparison_is_not_a_hidden_tag(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "limits.md"
    text = "Keep x < 10. The hidden variable is private."
    path.write_text("# Limits\n\n" + text)
    passage, = parse_document(path)
    assert text in passage.text
    path.write_text("# Limits\n\n<span hidden>private</span>")
    with pytest.raises(DocumentError, match="hidden HTML"):
        parse_document(path)


@pytest.mark.parametrize("tag", ["<script>", "<style>", "<!--", "<title>", "<textarea>"])
def test_example_cannot_mask_embedded_section(tmp_path, tag):
    source = tmp_path / "example.md"
    source.write_text(f"# Public\n\nUse the `{tag}` tag.\n\n<div>\n<h2>Restricted</h2>\n<p>secret</p>\n</div>")
    with pytest.raises(DocumentError, match="Embedded HTML"):
        parse_document(source)


@pytest.mark.parametrize("attr", ['aria-hidden="true"', 'style="opacity:0"', 'style="visibility:collapse"'])
def test_hidden_duplicate_is_refused(tmp_path, attr):
    source = tmp_path / "hidden.html"
    source.write_text(f"<p {attr}>Copy</p><p>Copy</p>")
    with pytest.raises(DocumentError, match="hidden HTML"):
        parse_document(source)


@pytest.mark.parametrize("before, after", [
    ("<p>This policy is withdrawn. alice@example.org</p>", ""),
    ("", "<footer>Withdrawn</footer>"),
])
def test_visible_qualifier_never_disappears(tmp_path, before, after):
    pytest.importorskip("docling")
    source = tmp_path / "qualified.html"
    source.write_text(before + "<h1>Limits</h1><p>SGD 500</p>" + after)
    try:
        passages = parse_document(source)
    except DocumentError as error:
        assert "visible HTML" in str(error)
        return
    assert "withdrawn" in " ".join(p.text for p in passages).lower()


@pytest.mark.parametrize("body, expected", [
    ("use foo_bar and x_y here", "use foo_bar and x_y here"),
    ("> q1\n> q2", "q1 q2"),
    ("[see [1]](url)", "see [1]"),
    ("```html\n<h2>Demo</h2>\n```", "<h2>Demo</h2>"),
    ("Use `<h2>Demo</h2>`", "<h2>Demo</h2>"),
    ("```text\n**x** &amp;\n```", "**x** &amp;"),
    ("## API **v2**.\n\nDetails", "API v2."),
])
def test_literal_markdown_and_punctuation(tmp_path, body, expected):
    pytest.importorskip("docling")
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n\n" + body)
    assert expected in parse_document(path)[-1].text


def test_code_info_cannot_supply_citation(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "code.md"
    raw = "```text\ntext\n```"
    path.write_text(raw)
    passage, = parse_document(path)
    assert passage.locator.charspan == (8, 12)


def test_alt_is_located_in_order_and_cannot_introduce_heading(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "alt.html"
    raw = ('<h1>Policy</h1><img src="fake alt=Restricted" alt="Restricted &amp; private">'
           '<p>Visible</p><h2>Next</h2><p>Other</p>')
    path.write_text(raw)
    first, second = parse_document(path)
    assert "Restricted & private" in first.text
    assert first.text.index("Restricted") < first.text.index("Visible")
    assert "Restricted" not in second.text
    assert raw[slice(*first.locator.charspan)].endswith("Visible")
    path.write_text('<img title="same" alt="same">')
    only, = parse_document(path)
    assert only.locator.charspan == (23, 27)
    path.write_text('<img alt="first" alt="second">')
    with pytest.raises(DocumentError):
        parse_document(path)
    path.write_text('<h1>Guide</h1><img alt="&lt;h2&gt;Example&lt;/h2&gt;">')
    only, = parse_document(path)
    assert "<h2>Example</h2>" in only.text


@pytest.mark.parametrize("icon", ["", '<i aria-hidden="true"></i>', '<span style="opacity:1"></span>'])
def test_full_page_metadata_not_a_body_citation(tmp_path, icon):
    pytest.importorskip("docling")
    path = tmp_path / "full.html"
    raw = '<html><head><title>A</title></head><body><h1>A</h1>' + icon + '<p>t</p></body></html>'
    path.write_text(raw)
    only, = parse_document(path)
    assert only.text.split() == ["A", "t"]
    assert only.locator.charspan == (raw.index("A</h1>"), raw.index("t</p>") + 1)


def test_footer_context_covers_all_sections(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "footer.html"
    path.write_text("<h1>A</h1><p>Public</p><h1>B</h1><p>More</p><footer>RESTRICTED</footer>")
    first, second = parse_document(path)
    assert first.document_context == second.document_context == ("RESTRICTED",)
