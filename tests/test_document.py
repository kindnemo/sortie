from collections import OrderedDict
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sortie.core.content_classifier import document
from sortie.core.content_classifier.text_model import MODEL_ID
from helpers import FakeBackend, E, CANDS, TEXT

DOC_TEXT = "my doc"
FAKE_PATH = "anything.pdf"   # extract_text is patched, so the file never needs to exist


# ── Fixtures and helpers ─────────────────────────────────────────────
@pytest.fixture(autouse=True)
def fresh_document_cache(monkeypatch):
    """Own cache reset, so this file doesn't depend on conftest.py.
    Must be an OrderedDict: the code calls move_to_end()."""
    monkeypatch.setattr(document, "_text_cache", OrderedDict())


def patch_text(monkeypatch, text=DOC_TEXT):
    """Make extract_text return fixed text (or None) without touching disk."""
    monkeypatch.setattr(document, "extract_text", lambda path: text)


def make_backend(monkeypatch, doc_vec, *, loaded=True, extra_text=None):
    """FakeBackend whose text vectors include the document's own text.

    FakeBackend.encode_texts looks up EVERY string, and the document text goes
    through encode_texts too, so DOC_TEXT needs an entry. image_vec is unused.
    """
    vecs = {**TEXT, DOC_TEXT: doc_vec, **(extra_text or {})}
    fake = FakeBackend(vecs, None, loaded=loaded)
    monkeypatch.setattr(document, "backend", fake)
    return fake


def key_for(cands):
    return tuple((name, tuple(prompts)) for name, prompts in cands)


# ── classify_document: the happy paths ───────────────────────────────
def test_picks_aligned_candidate(monkeypatch):
    patch_text(monkeypatch)
    make_backend(monkeypatch, E[1])
    r = document.classify_document(FAKE_PATH, CANDS)
    assert r is not None
    assert r.name == "memes"
    assert r.confidence == pytest.approx(1.0)
    assert isinstance(r.confidence, float)      # not np.float32 -> safe for SQLite


def test_unrelated_vector_still_returns_a_result(monkeypatch):
    patch_text(monkeypatch)
    make_backend(monkeypatch, E[3])
    r = document.classify_document(FAKE_PATH, CANDS)
    assert r is not None
    assert r.confidence == pytest.approx(0.0)


def test_embedding_is_the_documents_1d_vector(monkeypatch):
    """Guards the [0] in document_features: encode_texts returns 2D."""
    patch_text(monkeypatch)
    make_backend(monkeypatch, E[1])
    r = document.classify_document(FAKE_PATH, CANDS)
    assert r.embedding.ndim == 1
    assert r.embedding.shape == (4,)
    np.testing.assert_allclose(r.embedding, E[1])


def test_averaging_renormalizes(monkeypatch):
    patch_text(monkeypatch)
    make_backend(monkeypatch, E[0], extra_text={"a": E[0], "b": E[1]})
    r = document.classify_document(FAKE_PATH, [("shots", ["a", "b"])])
    assert r.confidence == pytest.approx(0.707, abs=1e-3)


# ── classify_document: abstaining ────────────────────────────────────
def test_no_extractable_text_returns_none_without_using_the_model(monkeypatch):
    patch_text(monkeypatch, None)            # scanned PDF, empty file, unsupported type...
    fake = make_backend(monkeypatch, E[1])
    assert document.classify_document(FAKE_PATH, CANDS) is None
    assert fake.text_calls == 0              # model never consulted


def test_unloaded_backend_returns_none(monkeypatch):
    patch_text(monkeypatch)
    fake = make_backend(monkeypatch, E[1], loaded=False)
    assert document.classify_document(FAKE_PATH, CANDS) is None
    assert fake.text_calls == 0


def test_extract_text_exception_is_contained(monkeypatch):
    def boom(path):
        raise RuntimeError("extraction exploded")

    monkeypatch.setattr(document, "extract_text", boom)
    make_backend(monkeypatch, E[1])
    assert document.classify_document(FAKE_PATH, CANDS) is None


def test_document_encoding_failure_is_contained(monkeypatch):
    class BrokenBackend(FakeBackend):
        def encode_texts(self, texts):
            raise RuntimeError("boom")

    patch_text(monkeypatch)
    monkeypatch.setattr(document, "backend", BrokenBackend(TEXT, None))
    assert document.classify_document(FAKE_PATH, CANDS) is None


def test_prompt_encoding_failure_is_not_contained_here(monkeypatch):
    """Documents current behavior: score_document only guards document_features.
    A failure while encoding the CATEGORY prompts escapes, and is caught one
    level up by the try/except in classify_content (tested in test_dispatch)."""
    class PromptsBroken(FakeBackend):
        def encode_texts(self, texts):
            if texts == [DOC_TEXT]:
                return np.stack([E[1]])
            raise RuntimeError("prompts failed")

    patch_text(monkeypatch)
    monkeypatch.setattr(document, "backend", PromptsBroken(TEXT, None))
    with pytest.raises(RuntimeError, match="prompts failed"):
        document.classify_document(FAKE_PATH, CANDS)


# ── model_name ───────────────────────────────────────────────────────
def test_model_name_falls_back_to_model_id(monkeypatch):
    patch_text(monkeypatch)
    make_backend(monkeypatch, E[1])          # FakeBackend has no model_name attribute
    assert document.classify_document(FAKE_PATH, CANDS).model_name == MODEL_ID


def test_model_name_comes_from_the_backend(monkeypatch):
    patch_text(monkeypatch)
    fake = make_backend(monkeypatch, E[1])
    fake.model_name = "custom-text:test"
    assert document.classify_document(FAKE_PATH, CANDS).model_name == "custom-text:test"


# ── _text_features cache ─────────────────────────────────────────────
def test_cache_hit_encodes_prompts_only_once(monkeypatch):
    fake = make_backend(monkeypatch, E[0])
    document._text_features(CANDS)
    document._text_features(CANDS)
    assert fake.text_calls == 1


def test_cache_keeps_prompts_across_documents(monkeypatch):
    """Two classifications = 2 document encodes + 1 prompt encode.
    The old `len(cache) > DOC_THRESHOLD` bug would make this 4."""
    patch_text(monkeypatch)
    fake = make_backend(monkeypatch, E[1])
    document.classify_document(FAKE_PATH, CANDS)
    document.classify_document(FAKE_PATH, CANDS)
    assert fake.text_calls == 3


def test_cache_is_bounded_and_evicts_the_oldest(monkeypatch):
    n = document.MAX_CACHE_ENTRIES + 1
    extra = {f"p{i}": E[0] for i in range(n)}
    make_backend(monkeypatch, E[0], extra_text=extra)
    cand_lists = [[(f"c{i}", [f"p{i}"])] for i in range(n)]

    for cands in cand_lists:
        document._text_features(cands)

    assert len(document._text_cache) == document.MAX_CACHE_ENTRIES
    assert key_for(cand_lists[0]) not in document._text_cache      # oldest evicted
    assert key_for(cand_lists[-1]) in document._text_cache         # newest kept


def test_recently_used_entry_survives_eviction(monkeypatch):
    n = document.MAX_CACHE_ENTRIES + 1
    extra = {f"p{i}": E[0] for i in range(n)}
    make_backend(monkeypatch, E[0], extra_text=extra)
    cand_lists = [[(f"c{i}", [f"p{i}"])] for i in range(n)]

    for cands in cand_lists[:-1]:                 # fill the cache exactly
        document._text_features(cands)
    document._text_features(cand_lists[0])        # touch the oldest -> now most recent
    document._text_features(cand_lists[-1])       # overflow by one

    assert key_for(cand_lists[0]) in document._text_cache          # survived
    assert key_for(cand_lists[1]) not in document._text_cache      # next-oldest evicted


# ── document_candidates ──────────────────────────────────────────────
def test_document_candidates_reads_the_documents_branch():
    tree = NS(children={
        "Images": NS(children={"m": NS(name="memes", prompts=["meme"])}),
        "Documents": NS(children={
            "r": NS(name="resume", prompts=["a resume"]),
            "c": NS(name="container", prompts=[]),
        }),
    })
    assert document.document_candidates(tree) == [("resume", ["a resume"])]


def test_document_candidates_without_documents_branch_is_empty():
    tree = NS(children={"Images": NS(children={})})
    assert document.document_candidates(tree) == []


def test_empty_candidates_returns_none_without_reading_or_encoding(monkeypatch):
    extract_calls = []

    def fake_extract(path):
        extract_calls.append(path)
        return DOC_TEXT

    monkeypatch.setattr(document, "extract_text", fake_extract)
    fake = make_backend(monkeypatch, E[1])

    assert document.classify_document(FAKE_PATH, []) is None
    assert document.score_document(FAKE_PATH, []) == (None, None)
    assert extract_calls == []
    assert fake.text_calls == 0