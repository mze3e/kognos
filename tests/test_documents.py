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
