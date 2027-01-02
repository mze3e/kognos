"""Text a reader cannot see is refused, and handling marks outside the body are kept."""
import time

import pytest

from kognos.documents import DocumentError, parse_document, source_text
from kognos.documents.chunker import _VisibleHTML
from kognos.documents.style import check_declarations, check_stylesheet

HIDING = [
    "display:none", "display : NONE !important", "display:/**/none", "display:no/**/ne", r"d\69splay:none",
    r"display:n\6fne", "display:var(--x)", "--x:none", "display:contents", "visibility:hidden",
    "visibility:collapse", "opacity:0", "opacity:.01", "opacity:1e-9", "font-size:0", "font-size:0px",
    "font-size:.001em", "font-size:1px", "font-size:10%", "font-size:calc(0px)", "font-size:xx-small",
    "font:0/0 a", "line-height:0", "height:0", "width:0px", "max-height:0", "max-width:0", "overflow:hidden",
    "color:#fff", "color:white", "color:transparent", "color:rgba(0,0,0,0)", "color:rgb(255, 255, 255)",
    "color:rgb(999,0,0)", "color:#0000", "color:#fefefe", "background:#000", "background-color:black",
    "background:url(x.png)", "position:absolute", "position:fixed", "left:-9999px", "top:-1px",
    "margin-left:-9999px", "margin-left:9999px", "margin:0 0 0 -500px", "text-indent:-9999px",
    "text-indent:9999px", "padding-left:5000%", "transform:scale(0)", "clip:rect(0,0,0,0)",
    "clip-path:inset(100%)", "filter:opacity(0)", "mask:none", "letter-spacing:-1em", "z-index:-1",
    "content:'x'", "font-family:url(blank)", "font-family:--blank", "background:rgb(999, 999, 0)", "width:5", "visibility", "color", "/* open", "a{b:c}",
    "display:table-column", "display:table-column-group", "font-size:0.5rem",
]
READABLE = [
    "", ";", "text-align:center; font-weight:bold", "opacity:1", "opacity:1.0", "color:#333", "color:rgb(10, 20, 30)",
    "color:inherit", "background:#ffffff;color:#000", "background-color:transparent", "margin:0 auto",
    "margin:1em 0 2px", "padding:10px 5%", "font-size:12pt", "font-size:large", "line-height:1.5",
    "border:1px solid #ccc", "width:100%", "max-width:800px", "display:table-cell", "font-family:'Open Sans', serif",
    "font-size:1rem", "font-size:2rem",
    "/* note */ color:navy", "page-break-after:always", "overflow:auto", "visibility:visible",
    "text-decoration:underline", "text-decoration:none", "orphans:2;widows:2",
]


@pytest.mark.parametrize("style", HIDING)
def test_style_that_can_hide_text_is_refused_wherever_it_applies(tmp_path, style):
    with pytest.raises(DocumentError, match="hidden HTML"):
        check_declarations(style)
    with pytest.raises(DocumentError, match="hidden HTML"):
        check_stylesheet(".x { %s }" % style)
    path = tmp_path / "hidden.html"
    for source in (f'<h1>A</h1><p style="{style}">secret</p><p>t</p>',
                   f"<style>.x {{ {style} }}</style><h1>A</h1><p class='x'>secret</p><p>t</p>"):
        path.write_text(source)
        with pytest.raises(DocumentError):
            parse_document(path)


@pytest.mark.parametrize("style", READABLE)
def test_common_readable_style_is_accepted(style):
    check_declarations(style)
    check_stylesheet("h1, p.a > b:hover { %s } @media print { p { %s } }" % (style, style))
    _VisibleHTML(f'<style>p {{ {style} }}</style><p style="{style}">Text</p>')


@pytest.mark.parametrize("sheet", [
    "@import url(x.css);", "@font-face { font-family: Blank }", "@media print { p { display:none } }",
    "p { color:navy", "} p { display:none }", "p { a { display:none } }", "<!-- p { color:navy } -->",
    r".a\62 { color:navy }", "<!-- p { color:navy }",
])
def test_unreadable_stylesheet_is_refused(sheet):
    with pytest.raises(DocumentError, match="hidden HTML"):
        check_stylesheet(sheet)


def test_hostile_stylesheet_is_checked_in_bounded_time():
    begin = time.monotonic()
    for sheet in ("/*" * 60_000, " " * 120_000, "@media " + "a" * 120_000, "p{}" * 20_000 + "{",
                  "@media x{" + "a{}" * 20_000, "/**/" * 40_000 + "p{color:navy}"):
        try:
            check_stylesheet(sheet)
        except DocumentError:
            pass
    assert time.monotonic() - begin < 10


@pytest.mark.parametrize("markup", [
    '<p style="display:none" style="">secret</p>', '<p hidden>secret</p>', '<div popover>secret</div>',
    '<dialog>secret</dialog>', '<noscript>secret</noscript>', '<datalist><option>secret</datalist>',
    '<video>secret</video>', '<canvas>secret</canvas>', '<object>secret</object>', '<iframe src="x"></iframe>',
    '<p aria-hidden=" TRUE ">secret</p>', '<font color="#ffffff">secret</font>', '<font size="0">secret</font>',
    '<table bgcolor="black"><tr><td>secret</table>', '<link rel="alternate Stylesheet" href="a.css">',
    '<svg style="display:none"><title>secret</title></svg>', '<svg hidden><title>secret</title></svg>',
    '<svg><text>secret</text></svg>', '<svg><desc>secret</desc></svg>', '<svg><g>secret</g></svg>',
    '<svg><foreignObject><p>secret</p></foreignObject></svg>', '<svg><title>a</title><title>secret</title></svg>',
    '<svg><svg></svg></svg>', '<svg>', '<svg/>', '<p>body</p><title>late</title>',
])
def test_markup_that_can_hide_text_is_refused(tmp_path, markup):
    pytest.importorskip("docling")
    path = tmp_path / "hidden.html"
    path.write_text("<h1>A</h1>" + markup + "<p>t</p>")
    with pytest.raises(DocumentError):
        _VisibleHTML(path.read_text())
    with pytest.raises(DocumentError):
        parse_document(path)


@pytest.mark.parametrize("head, context", [
    ("<title>RESTRICTED - client S1234567D</title>", ("RESTRICTED - client S1234567D",)),
    ('<title lang="en">Q&amp;A  &lt;draft&gt;\n note</title>', ("Q&A <draft> note",)),
    ('<meta name="Classification" content="restricted"><title>Plan</title>', ("restricted", "Plan")),
    ('<meta charset="utf-8"><meta name="viewport" content="width=1"><title> </title>', ()),
])
@pytest.mark.parametrize("wrap", ["<html><head>{}</head><body>{}</body></html>", "{}{}"])
def test_page_title_is_context_for_every_section(tmp_path, head, context, wrap):
    pytest.importorskip("docling")
    path = tmp_path / "titled.html"
    raw = wrap.format(head, "<h1>One</h1><p>first</p><h1>Two</h1><p>second</p><footer>Draft</footer>")
    path.write_text(raw)
    passages = parse_document(path)
    assert [item.document_context for item in passages] == [context + ("Draft",)] * 2
    assert passages[0].text.split() == ["One", "first"]
    assert raw[slice(*passages[0].locator.charspan)] == "One</h1><p>first"


@pytest.mark.parametrize("figure, words", [
    ('<svg viewBox="0 0 1 1"><title lang="en">Revenue &amp; cost</title><path d="M0"/></svg>', "Revenue & cost"),
    ("<svg><path d='M0'></path></svg>", ""),
    ('<figure><img src="a.png"><figcaption>Figure 1</figcaption></figure>', "Figure 1"),
    ('<figure><img src="a.png" alt="Chart"><figcaption>Figure <b>1</b></figcaption></figure>', "Chart Figure 1"),
])
def test_figures_keep_their_words_in_order(tmp_path, figure, words):
    pytest.importorskip("docling")
    path = tmp_path / "figure.html"
    raw = f"<h1>A</h1><p>before</p>{figure}<p>after</p><h1>B</h1><p>end</p>"
    path.write_text(raw)
    first, second = parse_document(path)
    assert first.text.split() == ["A", "before", *words.split(), "after"]
    assert second.text.split() == ["B", "end"]
    assert raw[slice(*first.locator.charspan)].endswith("after")


def test_formatted_list_item_stays_in_its_section(tmp_path):
    pytest.importorskip("docling")
    path = tmp_path / "list.html"
    path.write_text("<h1>A</h1><h2>B</h2><ul><li>x <b>y</b> z</li><li>w</li></ul><h2>C</h2><p>v</p>")
    texts = {item.locator.section_path: item.text.split() for item in parse_document(path)}
    assert texts == {("A",): ["A"], ("A", "B"): ["B", "x", "y", "z", "w"], ("A", "C"): ["C", "v"]}


def _word(path, edit=lambda document: None):
    from docx import Document
    document = Document()
    document.add_heading("A", level=1)
    document.add_paragraph("visible")
    edit(document)
    document.save(path)
    return path


def test_word_header_footer_and_title_are_context(tmp_path):
    pytest.importorskip("docling")

    def edit(document):
        document.core_properties.title = "Client plan"
        document.core_properties.comments = ""
        document.sections[0].header.paragraphs[0].text = "RESTRICTED"
        document.sections[0].footer.paragraphs[0].text = "Do not  copy"
        document.add_heading("B", level=1)
    path = _word(tmp_path / "marked.docx", edit)
    passages = parse_document(path)
    assert len(passages) == 2
    for item in passages:
        assert set(item.document_context) == {"Client plan", "RESTRICTED", "Do not copy"}
        assert "RESTRICTED" not in item.text
    assert "RESTRICTED" not in source_text(path)


@pytest.mark.parametrize("kind", ["run", "style", "based", "small", "white", "header"])
def test_hidden_word_text_is_refused(tmp_path, kind):
    pytest.importorskip("docling")
    from docx.enum.style import WD_STYLE_TYPE
    from docx.shared import Pt, RGBColor

    def edit(document):
        paragraph = document.sections[0].header.paragraphs[0] if kind == "header" else document.add_paragraph()
        run = paragraph.add_run("secret")
        if kind in {"run", "header"}:
            run.font.hidden = True
        elif kind == "small":
            run.font.size = Pt(1)
        elif kind == "white":
            run.font.color.rgb = RGBColor(255, 255, 255)
        else:
            style = document.styles.add_style("Quiet", WD_STYLE_TYPE.CHARACTER)
            style.font.hidden = True
            child = document.styles.add_style("Child", WD_STYLE_TYPE.CHARACTER)
            child.base_style = style
            run.style = child if kind == "based" else style
    path = _word(tmp_path / "hidden.docx", edit)
    with pytest.raises(DocumentError, match="Word text"):
        parse_document(path)


def test_word_run_with_hiding_turned_off_is_visible(tmp_path):
    pytest.importorskip("docling")

    def edit(document):
        document.add_paragraph().add_run("shown").font.hidden = False
    assert "shown" in parse_document(_word(tmp_path / "shown.docx", edit))[0].text


@pytest.mark.parametrize("markup, reason", [
    ("<header>a", "Unclosed document qualifier"), ("<h1>a", "Unclosed HTML heading"),
    ("<svg><path d='M0'>", "Unclosed HTML title"), ("<style>p{", "Unclosed HTML title"),
    ("<svg><title>a</svg>", "SVG title|Unclosed HTML title"), ("<svg></title></svg>", "SVG title"), ("<svg/>", "Empty SVG"),
    ("<svg><title/></svg>", "Empty SVG"), ("<svg><desc>a</desc></svg>", "SVG <desc>"),
    ("<svg><text/></svg>", "SVG <text>"), ("<svg>a</svg>", "SVG text"), ("<svg><svg>", "Nested SVG"),
    ("<header><footer>a</footer></header>", "Nested document"), ("</footer>", "Ambiguous document"),
    ("<header>a</footer>", "Ambiguous document"), ("<h1><h2>a</h2></h1>", "Nested HTML heading"),
    ("</h1>", "Mismatched HTML"), ("<h1>a</h2>", "Mismatched HTML"),
    ("<template><template></template></template>", "nested HTML templates"),
    ('<img alt="a" alt="b">', "repeated attribute"), ("<img alt>", "image description"),
    ('<img alt="a"/src="b">', "image attributes"), ("a<title>b</title>", "after body text"),
    ('<p style="color">a</p>', "unsupported style 'color'"), ('<p style="\\">a</p>', "unsupported style"),
    ("<style><p</style>", "unsupported style '<p'"),
])
def test_ambiguous_markup_names_its_reason(markup, reason):
    with pytest.raises(DocumentError, match=reason):
        _VisibleHTML(markup)


@pytest.mark.parametrize("markup, reason", [
    ("<title>a</title>", "after body text"), ("<svg></svg>", "unsupported in Markdown"),
    ("x\n<h2>a</h2>", "Embedded HTML"), ("<template>a</template>", "Embedded HTML"),
])
def test_markdown_refuses_page_level_html(markup, reason):
    with pytest.raises(DocumentError, match=reason):
        _VisibleHTML(markup, markdown=True)


@pytest.mark.parametrize("markup, visible", [
    ("<dialog open>a</dialog>", "a"), ('<i aria-hidden="true"></i>a', "a"),
    ('<svg aria-hidden="true"><path/></svg>a', "a"), ('<link rel="icon" href="x">a', "a"),
    ('<a rel="stylesheet">a</a>', "a"), ('<font color="navy" size="+2">a</font>', "a"),
    ('<font size="3">a</font>', "a"), ('<body text="#000000" bgcolor="#ffffff">a</body>', "a"),
    ('<table bgcolor="ivory"><tr><td>a</table>', "a"), ('<option text="white" size="0">a</option>', "a"),
    ("<template><h1 hidden>x</h1><header></template>a", "a"), ("<head><style>\n p{}</style>\n</head>a", "a"),
    ("<title>x</title>\n<p>a</p>", "a"), ("<head><title>x</title></head>a", "a"),
    ("<script>if (a) { '<p hidden>' }</script>a", "a"),
])
def test_ordinary_markup_is_not_refused(markup, visible):
    page = _VisibleHTML(markup)
    assert "".join(page.source[at:at + size] for at, size in page.ranges).strip() == visible


def test_empty_metadata_is_not_context():
    page = _VisibleHTML('<meta name="classification" content=" "><meta name="viewport" content="x"><title></title>')
    assert page.context == []


def test_malformed_word_properties_are_not_taken_as_hidden(tmp_path):
    pytest.importorskip("docling")
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    from docx.shared import Pt, RGBColor

    def edit(document):
        run = document.add_paragraph("", style="List Bullet").add_run("shown")
        run.font.size, run.font.color.rgb = Pt(4), RGBColor(0x20, 0x20, 0x20)
        run._r.get_or_add_rPr().append(parse_xml(f'<w:color {nsdecls("w")} w:val="auto"/>'))
    assert "shown" in " ".join(item.text for item in parse_document(_word(tmp_path / "shown.docx", edit)))
