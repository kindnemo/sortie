import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace as NS

from sortie.core.content_classifier import image, document, dispatch
from sortie.core.content_classifier.clip_model import MODEL_ID
from sortie.core.content_classifier.text_model import MODEL_ID as DOC_MODEL_ID
from sortie.core.content_classifier.dispatch import (
    classify_content, NO_OPINION, NEEDS_REVIEW,
)
from helpers import FakeBackend, E, TEXT

DOC_TEXT = "my doc"


@pytest.fixture
def sample_doc(tmp_path):
    """Create a dummy PDF path (extract_text is patched in unit tests)."""
    p = tmp_path / "sample.pdf"
    p.write_text("placeholder")
    return p


def patch_doc_text(monkeypatch, text=DOC_TEXT):
    """Make document.extract_text return fixed text (or None) without parsing PDFs."""
    monkeypatch.setattr(document, "extract_text", lambda path: text)


def make_doc_backend(monkeypatch, doc_vec, *, loaded=True, extra_text=None):
    vecs = {**TEXT, "report": E[1], DOC_TEXT: doc_vec, **(extra_text or {})}
    fake = FakeBackend(vecs, None, loaded=loaded)
    monkeypatch.setattr(document, "backend", fake)
    return fake


# ── Fake trees ───────────────────────────────────────────────────────
# Main tree with candidates under Images
TREE = NS(children={"Images": NS(children={
    "d": NS(name="deserts", prompts=["desert"]),
    "m": NS(name="memes",   prompts=["meme"]),
    "s": NS(name="shots",   prompts=["shot"]),
})})

# Tree with no subcategories under Images
EMPTY_TREE = NS(children={"Images": NS(children={})})

# Tree with no subcategories under Documents
EMPTY_DOCS_TREE = NS(children={"Documents": NS(children={})})

# Tree with Images, Documents, and an unhandled top-level category (for gate 1 test)
TREE_WITH_DOCS = NS(children={
    "Images": NS(children={
        "d": NS(name="deserts", prompts=["desert"]),
        "m": NS(name="memes",   prompts=["meme"]),
        "s": NS(name="shots",   prompts=["shot"]),
    }),
    "Documents": NS(children={
        "r": NS(name="reports", prompts=["report"]),
    }),
    "Videos": NS(children={
        "c": NS(name="clips", prompts=["report"]),
    }),
})


# ── Broken backend for containment test ──────────────────────────────
class BrokenBackend(FakeBackend):
    def encode_texts(self, texts):
        raise RuntimeError("boom")


# ── Gate tests ───────────────────────────────────────────────────────
def test_confident_match(monkeypatch, sample_image):
    """Image vector E[1] aligns with 'meme' → subfolder 'memes', confidence ~1.0."""
    monkeypatch.setattr(image, "backend", FakeBackend(TEXT, E[1]))
    d = classify_content(sample_image, "Images", TREE)
    assert d.subfolder == "memes"
    assert d.confidence == pytest.approx(1.0)
    assert d.embedding is not None
    assert d.model_name == MODEL_ID
    assert d.modality == "image"


def test_below_threshold(monkeypatch, sample_image):
    """Image vector E[3] orthogonal to all → NEEDS_REVIEW, confidence 0.0 (not None)."""
    monkeypatch.setattr(image, "backend", FakeBackend(TEXT, E[3]))
    d = classify_content(sample_image, "Images", TREE)
    assert d.subfolder == NEEDS_REVIEW
    assert d.confidence == pytest.approx(0.0)
    assert d.confidence is not None   # judged but unsure, NOT "never looked"
    assert d.embedding is not None
    assert d.model_name == MODEL_ID
    assert d.modality == "image"


def test_wrong_category(monkeypatch, sample_image):
    """Unhandled top_category='Videos' → Gate 1 rejects → NO_OPINION.

    Even when the tree has Videos children with prompts, Gate 1 rejects
    before either classifier inspects the file.
    """
    monkeypatch.setattr(image, "backend", FakeBackend({**TEXT, "report": E[1]}, E[1]))
    d = classify_content(sample_image, "Videos", TREE_WITH_DOCS)
    assert d == NO_OPINION


def test_unsupported_extension(monkeypatch, tmp_path):
    """A .gif image under Images → Gate 2 rejects → NO_OPINION.

    We save a real image as .gif so PIL CAN open it. Without gate 2,
    CLIP would happily classify it and return a real result.
    """
    p = tmp_path / "funny.gif"
    Image.new("RGB", (8, 8)).save(p)
    monkeypatch.setattr(image, "backend", FakeBackend(TEXT, E[1]))
    d = classify_content(p, "Images", TREE)
    assert d == NO_OPINION


def test_no_candidates(monkeypatch, sample_image):
    """Tree has no subcategories under Images → Gate 3 rejects → NO_OPINION.

    Assert the model was never asked to encode anything — without gate 3,
    encode_texts([]) would crash, but that's the wrong reason to pass.
    """
    fake = FakeBackend(TEXT, E[1])
    monkeypatch.setattr(image, "backend", fake)
    d = classify_content(sample_image, "Images", EMPTY_TREE)
    assert d == NO_OPINION
    assert fake.text_calls == 0   # model was never consulted


def test_model_unavailable(monkeypatch, sample_image):
    """Backend refuses to load → Gate 4 rejects → NO_OPINION."""
    monkeypatch.setattr(image, "backend", FakeBackend(TEXT, E[1], loaded=False))
    d = classify_content(sample_image, "Images", TREE)
    assert d == NO_OPINION


def test_missing_file(monkeypatch, tmp_path):
    """File doesn't exist → classify_image returns None → Gate 4 → NO_OPINION."""
    monkeypatch.setattr(image, "backend", FakeBackend(TEXT, E[1]))
    d = classify_content(tmp_path / "ghost.jpg", "Images", TREE)
    assert d == NO_OPINION


def test_containment(monkeypatch, sample_image):
    """encode_texts raises → try/except catches it → NO_OPINION, no exception escapes."""
    monkeypatch.setattr(image, "backend", BrokenBackend(TEXT, E[1]))
    d = classify_content(sample_image, "Images", TREE)
    assert d == NO_OPINION


# ── Threshold passthrough ────────────────────────────────────────────
def test_threshold_reaches_pick_folder(monkeypatch, sample_image):
    """Perfect match + high threshold → NEEDS_REVIEW, proving threshold is forwarded."""
    monkeypatch.setattr(image, "backend", FakeBackend(TEXT, E[1]))
    d = classify_content(sample_image, "Images", TREE, threshold=1.5)
    assert d.subfolder == NEEDS_REVIEW
    assert d.confidence == pytest.approx(1.0)


# ── Real tree test ───────────────────────────────────────────────────
class AnyTextBackend(FakeBackend):
    """A fake that returns a consistent unit vector for any prompt string."""
    def encode_texts(self, texts):
        self.text_calls += 1
        import numpy as np
        # Return a unit vector along dim 0 for every prompt
        return np.tile(E[0], (len(texts), 1))


def test_real_tree_has_candidates(monkeypatch, sample_image):
    """Load the actual category YAML and verify classify_content finds candidates.

    Catches key-casing mismatches between the fake tree and the real one.
    """
    from sortie.core.config import CategoryNode
    real_tree = CategoryNode.load_category_tree()

    monkeypatch.setattr(image, "backend", AnyTextBackend({}, E[0]))
    d = classify_content(sample_image, "Images", real_tree)
    # Should NOT be NO_OPINION — the real tree has Image subcategories
    assert d != NO_OPINION
    assert d.subfolder is not None
    assert d.confidence is not None
    assert d.modality == "image"


# ── Document gate tests ──────────────────────────────────────────────
def test_document_confident_match(monkeypatch, sample_doc):
    """Document vector E[1] aligns with 'report' → 'reports', modality='document'."""
    patch_doc_text(monkeypatch)
    make_doc_backend(monkeypatch, E[1])
    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS)
    assert d.subfolder == "reports"
    assert d.confidence == pytest.approx(1.0)
    assert d.embedding is not None
    assert d.model_name == DOC_MODEL_ID
    assert d.modality == "document"


def test_document_below_threshold(monkeypatch, sample_doc):
    """Document vector E[3] orthogonal to all → NEEDS_REVIEW, confidence 0.0."""
    patch_doc_text(monkeypatch)
    make_doc_backend(monkeypatch, E[3])
    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS)
    assert d.subfolder == NEEDS_REVIEW
    assert d.confidence == pytest.approx(0.0)
    assert d.confidence is not None
    assert d.embedding is not None
    assert d.model_name == DOC_MODEL_ID
    assert d.modality == "document"


@pytest.mark.parametrize("filename", ["notes.rtf", "photo.jpg"])
def test_document_unsupported_extension(monkeypatch, tmp_path, filename):
    """Unsupported document extensions (.rtf, .jpg) → Gate 2 rejects before text extraction."""
    p = tmp_path / filename
    p.write_text("some content")
    extract_calls = []
    monkeypatch.setattr(document, "extract_text", lambda path: extract_calls.append(path))
    fake = make_doc_backend(monkeypatch, E[1])

    d = classify_content(p, "Documents", TREE_WITH_DOCS)
    assert d == NO_OPINION
    assert extract_calls == []
    assert fake.text_calls == 0


def test_document_no_candidates(monkeypatch, sample_doc):
    """Tree has no subcategories under Documents → Gate 3 rejects → NO_OPINION."""
    extract_calls = []
    monkeypatch.setattr(document, "extract_text", lambda path: extract_calls.append(path))
    fake = make_doc_backend(monkeypatch, E[1])

    d = classify_content(sample_doc, "Documents", EMPTY_DOCS_TREE)
    assert d == NO_OPINION
    assert extract_calls == []
    assert fake.text_calls == 0


def test_document_no_extractable_text(monkeypatch, sample_doc):
    """Scanned/empty document returns None from extract_text → Gate 4 → NO_OPINION."""
    patch_doc_text(monkeypatch, None)
    fake = make_doc_backend(monkeypatch, E[1])

    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS)
    assert d == NO_OPINION
    assert fake.text_calls == 0


def test_document_model_unavailable(monkeypatch, sample_doc):
    """Document backend refuses to load → Gate 4 rejects → NO_OPINION."""
    patch_doc_text(monkeypatch)
    make_doc_backend(monkeypatch, E[1], loaded=False)

    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS)
    assert d == NO_OPINION


def test_document_containment(monkeypatch, sample_doc):
    """Prompt encoding error escapes score_document → caught by classify_content → NO_OPINION."""
    class PromptsBroken(FakeBackend):
        def encode_texts(self, texts):
            if texts == [DOC_TEXT]:
                return np.stack([E[1]])
            raise RuntimeError("prompts failed")

    patch_doc_text(monkeypatch)
    monkeypatch.setattr(document, "backend", PromptsBroken(TEXT, None))
    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS)
    assert d == NO_OPINION


def test_document_threshold_reaches_pick_folder(monkeypatch, sample_doc):
    """Explicit threshold overrides DOC_THRESHOLD."""
    patch_doc_text(monkeypatch)
    make_doc_backend(monkeypatch, E[1])
    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS, threshold=1.5)
    assert d.subfolder == NEEDS_REVIEW
    assert d.confidence == pytest.approx(1.0)
    assert d.modality == "document"


def test_document_uses_doc_threshold_by_default(monkeypatch, sample_doc):
    """Default threshold=None selects DOC_THRESHOLD for Documents, not image THRESHOLD."""
    patch_doc_text(monkeypatch)
    doc_vec = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32) / np.sqrt(2.0)
    make_doc_backend(monkeypatch, doc_vec)
    monkeypatch.setattr(dispatch, "THRESHOLD", 0.22)
    monkeypatch.setattr(dispatch, "DOC_THRESHOLD", 0.9)

    d = classify_content(sample_doc, "Documents", TREE_WITH_DOCS)
    assert d.subfolder == NEEDS_REVIEW
    assert d.confidence == pytest.approx(1 / np.sqrt(2), abs=1e-3)
    assert d.modality == "document"


def test_real_tree_has_document_candidates(monkeypatch, tmp_path):
    """Load the actual category YAML and classify a real .txt document end-to-end."""
    from sortie.core.config import CategoryNode

    real_tree = CategoryNode.load_category_tree()
    doc_file = tmp_path / "invoice.txt"
    doc_file.write_text(
        "Invoice number 1042, bill to Acme Corp, subtotal 100.00, tax 8.00, amount due 108.00."
    )

    monkeypatch.setattr(document, "backend", AnyTextBackend({}, None))
    d = classify_content(doc_file, "Documents", real_tree)
    assert d != NO_OPINION
    assert d.subfolder is not None
    assert d.confidence is not None
    assert d.modality == "document"
