import sys
from types import ModuleType

import numpy as np
import pytest

from sortie.core.content_classifier import clip_model, text_model


@pytest.fixture(autouse=True)
def reset_text_model_state():
    text_model._model = None
    text_model._load_failed = False
    yield
    text_model._model = None
    text_model._load_failed = False


def fake_sentence_transformers(monkeypatch, *, fail=False):
    """Install a fake sentence_transformers module and return its call log."""
    calls = {"init": [], "encode": []}

    class FakeSentenceTransformer:
        def __init__(self, name):
            calls["init"].append(name)
            if fail:
                raise RuntimeError("download failed")

        def encode(self, texts, **kwargs):
            calls["encode"].append((list(texts), kwargs))
            return np.ones((len(texts), 384), dtype=np.float32)

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return calls


# ---------- load_text_model ----------

def test_importing_module_does_not_load_model(monkeypatch):
    calls = fake_sentence_transformers(monkeypatch)

    assert text_model._model is None
    assert calls["init"] == []


def test_load_text_model_loads_once_and_caches(monkeypatch):
    calls = fake_sentence_transformers(monkeypatch)

    assert text_model.load_text_model() is True
    assert text_model._model is not None
    assert calls["init"] == [text_model.MODEL_NAME]

    # The expensive construction happens only once per process.
    assert text_model.load_text_model() is True
    assert calls["init"] == [text_model.MODEL_NAME]


def test_load_text_model_caches_failure_without_retrying(monkeypatch):
    calls = fake_sentence_transformers(monkeypatch, fail=True)

    assert text_model.load_text_model() is False
    assert text_model._load_failed is True
    assert text_model._model is None

    # A failed load is remembered, so we don't retry an expensive download.
    assert text_model.load_text_model() is False
    assert len(calls["init"]) == 1


def test_load_fails_cleanly_when_library_is_missing(monkeypatch):
    # A None entry in sys.modules makes "import sentence_transformers" raise ImportError.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    assert text_model.load_text_model() is False
    assert text_model._load_failed is True


# ---------- TextBackend ----------

def test_is_loaded_reflects_state(monkeypatch):
    fake_sentence_transformers(monkeypatch)
    backend = text_model.TextBackend()

    assert backend.is_loaded() is False
    assert backend.ensure_loaded() is True
    assert backend.is_loaded() is True


def test_backend_exposes_model_id():
    assert text_model.MODEL_ID == text_model.MODEL_NAME
    assert text_model.backend.model_name == text_model.MODEL_ID


def test_model_id_differs_from_clip_model_id():
    # Stored embeddings are filtered by model_name. If these ever matched,
    # 384-dim text vectors and 512-dim CLIP vectors could be mixed up.
    assert text_model.MODEL_ID != clip_model.MODEL_ID


def test_encode_texts_loads_lazily_and_returns_embeddings(monkeypatch):
    calls = fake_sentence_transformers(monkeypatch)
    backend = text_model.TextBackend()

    result = backend.encode_texts(["an invoice", "a resume"])

    assert calls["init"] == [text_model.MODEL_NAME]   # loaded on first use
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 384)


def test_encode_texts_requests_normalized_numpy_output(monkeypatch):
    calls = fake_sentence_transformers(monkeypatch)

    text_model.TextBackend().encode_texts(["a", "b", "c"])

    texts, kwargs = calls["encode"][0]
    assert texts == ["a", "b", "c"]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True


def test_encode_texts_raises_when_model_cannot_load(monkeypatch):
    calls = fake_sentence_transformers(monkeypatch, fail=True)

    with pytest.raises(RuntimeError, match="not loaded"):
        text_model.TextBackend().encode_texts(["anything"])

    assert calls["encode"] == []   # never reached the model