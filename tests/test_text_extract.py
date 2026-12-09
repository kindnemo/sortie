import sys
from types import ModuleType

import pytest

from sortie.core.content_classifier import text_extract
from sortie.core.content_classifier.text_extract import (
    MAX_CHARS,
    MAX_PDF_PAGES,
    MIN_CHARS,
    extract_text,
)

LONG_TEXT = "This is a perfectly ordinary sentence that is long enough to count as real text. " * 3


# ---------- plain text ----------

def test_txt_returns_text(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text(LONG_TEXT, encoding="utf-8")

    result = extract_text(p)

    assert result is not None
    assert result.startswith("This is a perfectly ordinary sentence")


def test_md_is_supported(tmp_path):
    p = tmp_path / "readme.md"
    p.write_text(LONG_TEXT, encoding="utf-8")

    assert extract_text(p) is not None


def test_extension_check_ignores_case(tmp_path):
    p = tmp_path / "NOTES.TXT"
    p.write_text(LONG_TEXT, encoding="utf-8")

    assert extract_text(p) is not None


def test_accepts_str_path(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text(LONG_TEXT, encoding="utf-8")

    assert extract_text(str(p)) is not None


def test_invalid_utf8_bytes_do_not_discard_the_file(tmp_path):
    p = tmp_path / "messy.txt"
    p.write_bytes(LONG_TEXT.encode("utf-8") + b"\xff\xfe\xfa")

    assert extract_text(p) is not None


# ---------- None cases ----------

def test_short_text_returns_none(tmp_path):
    p = tmp_path / "tiny.txt"
    p.write_text("too short", encoding="utf-8")

    assert extract_text(p) is None


def test_empty_file_returns_none(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_bytes(b"")

    assert extract_text(p) is None


def test_whitespace_only_returns_none(tmp_path):
    p = tmp_path / "blank.txt"
    p.write_text("   \n\n\t  " * 50, encoding="utf-8")

    assert extract_text(p) is None


@pytest.mark.parametrize("name", ["photo.png", "old.doc", "slides.pptx", "noext"])
def test_unsupported_extension_returns_none(tmp_path, name):
    p = tmp_path / name
    p.write_text(LONG_TEXT, encoding="utf-8")  # plenty of text, still unsupported

    assert extract_text(p) is None


def test_missing_file_returns_none(tmp_path):
    assert extract_text(tmp_path / "ghost.txt") is None


def test_garbage_bytes_named_pdf_return_none(tmp_path):
    p = tmp_path / "fake.pdf"
    p.write_bytes(b"this is definitely not a pdf" * 10)

    assert extract_text(p) is None  # must not raise


def test_garbage_bytes_named_docx_return_none(tmp_path):
    p = tmp_path / "fake.docx"
    p.write_bytes(b"this is definitely not a docx" * 10)

    assert extract_text(p) is None  # must not raise


# ---------- cleaning and limits ----------

def test_whitespace_is_collapsed(tmp_path):
    p = tmp_path / "spaced.txt"
    p.write_text("word1\n\n\n   word2\t\tword3   " + "filler " * 20, encoding="utf-8")

    result = extract_text(p)

    assert result.startswith("word1 word2 word3 filler")
    assert "\n" not in result
    assert "  " not in result


def test_result_is_truncated_to_max_chars(tmp_path):
    p = tmp_path / "long.txt"
    p.write_text("a" * (MAX_CHARS * 3), encoding="utf-8")

    result = extract_text(p)

    assert len(result) == MAX_CHARS


def test_custom_max_chars(tmp_path):
    p = tmp_path / "long.txt"
    p.write_text("a" * 500, encoding="utf-8")

    assert len(extract_text(p, max_chars=100)) == 100


def test_custom_min_chars(tmp_path):
    p = tmp_path / "short.txt"
    p.write_text("a" * 20, encoding="utf-8")

    assert extract_text(p) is None                 # below default MIN_CHARS
    assert extract_text(p, min_chars=10) == "a" * 20


def test_min_chars_boundary_is_inclusive(tmp_path):
    p = tmp_path / "edge.txt"
    p.write_text("a" * MIN_CHARS, encoding="utf-8")

    assert extract_text(p) == "a" * MIN_CHARS


# ---------- pdf (pdfplumber faked, like open_clip in test_clip_model.py) ----------

def fake_pdfplumber(monkeypatch, page_texts, *, fail=False):
    """Install a fake pdfplumber. Returns a list recording which pages were read."""
    pages_read = []

    class FakePage:
        def __init__(self, index, text):
            self.index = index
            self.text = text

        def extract_text(self):
            pages_read.append(self.index)
            return self.text

    class FakePDF:
        def __init__(self):
            self.pages = [FakePage(i, t) for i, t in enumerate(page_texts)]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_open(path):
        if fail:
            raise RuntimeError("encrypted")
        return FakePDF()

    module = ModuleType("pdfplumber")
    module.open = fake_open
    monkeypatch.setitem(sys.modules, "pdfplumber", module)
    return pages_read


def test_pdf_text_is_extracted(tmp_path, monkeypatch):
    fake_pdfplumber(monkeypatch, ["INVOICE #1042 " + LONG_TEXT])
    p = tmp_path / "invoice.pdf"
    p.write_bytes(b"%PDF-fake")

    result = extract_text(p)

    assert result.startswith("INVOICE #1042")


def test_pdf_reads_only_the_first_pages(tmp_path, monkeypatch):
    pages_read = fake_pdfplumber(monkeypatch, ["short page text"] * 10)
    p = tmp_path / "book.pdf"
    p.write_bytes(b"%PDF-fake")

    extract_text(p)

    assert pages_read == list(range(MAX_PDF_PAGES))


def test_pdf_stops_early_once_enough_text_is_collected(tmp_path, monkeypatch):
    pages_read = fake_pdfplumber(monkeypatch, ["a" * 150, "b" * 150])
    p = tmp_path / "dense.pdf"
    p.write_bytes(b"%PDF-fake")

    extract_text(p, max_chars=100)

    assert pages_read == [0]  # first page alone already exceeded the limit


def test_pdf_page_with_no_text_layer_is_skipped_safely(tmp_path, monkeypatch):
    # pdfplumber returns None for pages without a text layer
    fake_pdfplumber(monkeypatch, [None, "x" * 60])
    p = tmp_path / "mixed.pdf"
    p.write_bytes(b"%PDF-fake")

    assert extract_text(p) == "x" * 60


def test_scanned_pdf_with_no_text_returns_none(tmp_path, monkeypatch):
    fake_pdfplumber(monkeypatch, [None, None])
    p = tmp_path / "scan.pdf"
    p.write_bytes(b"%PDF-fake")

    assert extract_text(p) is None


def test_pdf_library_error_is_contained(tmp_path, monkeypatch):
    fake_pdfplumber(monkeypatch, [], fail=True)
    p = tmp_path / "locked.pdf"
    p.write_bytes(b"%PDF-fake")

    assert extract_text(p) is None


# ---------- docx (real python-docx, built in the test) ----------

@pytest.fixture
def docx_module():
    return pytest.importorskip("docx")


def test_docx_paragraphs_are_extracted(tmp_path, docx_module):
    doc = docx_module.Document()
    doc.add_paragraph("Employment Agreement between the parties named below.")
    doc.add_paragraph("The employee agrees to the terms and conditions set out here.")
    p = tmp_path / "contract.docx"
    doc.save(p)

    result = extract_text(p)

    assert "Employment Agreement" in result
    assert "terms and conditions" in result


def test_docx_table_text_is_included(tmp_path, docx_module):
    doc = docx_module.Document()
    doc.add_paragraph("Invoice")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Consulting services rendered in November"
    table.rows[0].cells[1].text = "Total due: 1200 USD"
    p = tmp_path / "invoice.docx"
    doc.save(p)

    result = extract_text(p)

    assert "Consulting services" in result
    assert "Total due" in result


def test_docx_with_no_text_returns_none(tmp_path, docx_module):
    doc = docx_module.Document()
    p = tmp_path / "blank.docx"
    doc.save(p)

    assert extract_text(p) is None


# ---------- module hygiene ----------

def test_supported_extensions_cover_the_documented_formats():
    assert text_extract.SUPPORTED_EXTENSIONS == {".pdf", ".docx", ".txt", ".md"}