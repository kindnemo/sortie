import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# The sentence model only reads roughly the first 128 word-pieces (~500 chars),
# so extracting more than a couple of thousand characters is wasted work.
MAX_CHARS = 2000
# Below this, the file almost certainly has no real text layer (scanned PDF,
# image-only docx, empty file). None tells the caller "no opinion".
MIN_CHARS = 50
# The top of a document is where "INVOICE", "EXPERIENCE", "AGREEMENT" appear.
MAX_PDF_PAGES = 2

PLAIN_TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx"} | PLAIN_TEXT_EXTENSIONS


def _clean(text: str) -> str:
    """Collapse runs of whitespace (including newlines) into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _extract_pdf(path: Path, max_chars: int) -> str:
    # Imported lazily so the module can be imported without pdfplumber installed.
    import pdfplumber

    parts = []
    total = 0
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages[:MAX_PDF_PAGES]:
            page_text = page.extract_text() or ""  # None on pages without a text layer
            parts.append(page_text)
            total += len(page_text)
            if total >= max_chars:
                break
    return "\n".join(parts)


def _extract_docx(path: Path, max_chars: int) -> str:
    import docx  # the python-docx package is imported as "docx"

    document = docx.Document(str(path))
    parts = []
    total = 0

    for paragraph in document.paragraphs:
        parts.append(paragraph.text)
        total += len(paragraph.text)
        if total >= max_chars:
            return "\n".join(parts)

    # Invoices and resumes in Word are often laid out as tables. Note that this
    # appends table text after all paragraphs, so original ordering is lost.
    # That's fine: we only need the words, not the layout.
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
                total += len(cell.text)
                if total >= max_chars:
                    return "\n".join(parts)

    return "\n".join(parts)


def _extract_plain(path: Path, max_chars: int) -> str:
    # errors="ignore" so a stray bad byte doesn't discard the whole file.
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read(max_chars * 2)  # read a bit extra; whitespace gets collapsed later


def extract_text(path, max_chars: int = MAX_CHARS, min_chars: int = MIN_CHARS) -> str | None:
    """
    Extract the leading text of a document for classification.

    Supports .pdf (first pages only), .docx (paragraphs, then tables),
    and .txt / .md. Never raises: any failure is logged and returns None.

    Args:
        path (str or Path): the document to read.
        max_chars (int): the result is truncated to this many characters.
        min_chars (int): if the cleaned text is shorter than this, treat the
                         file as having no usable text.
    Returns:
        str or None: cleaned, whitespace-collapsed text, or None if the
                     extension is unsupported, the file can't be read, or
                     there is too little text (e.g. a scanned PDF).
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        return None

    try:
        if ext == ".pdf":
            raw = _extract_pdf(path, max_chars)
        elif ext == ".docx":
            raw = _extract_docx(path, max_chars)
        else:
            raw = _extract_plain(path, max_chars)
    except Exception:
        # Encrypted PDFs, corrupt files, locked files, missing library, etc.
        logger.exception("text extraction failed for %s", path)
        return None

    text = _clean(raw)
    if len(text) < min_chars:
        return None

    return text[:max_chars]