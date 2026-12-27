from contextlib import nullcontext
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from sortie.core.content_classifier import clip_model


@pytest.fixture(autouse=True)
def reset_clip_model_state():
    clip_model._model = None
    clip_model._preprocess = None
    clip_model._tokenizer = None
    clip_model._load_failed = False
    yield
    clip_model._model = None
    clip_model._preprocess = None
    clip_model._tokenizer = None
    clip_model._load_failed = False


def fake_open_clip(monkeypatch, *, fail_tokenizer=False):
    calls = {"create": [], "eval": 0, "tokenizer": []}
    preprocess = object()
    tokenizer = object()

    class FakeModel:
        def eval(self):
            calls["eval"] += 1

    model = FakeModel()

    def create_model_and_transforms(name, *, pretrained):
        calls["create"].append((name, pretrained))
        return model, object(), preprocess

    def get_tokenizer(name):
        calls["tokenizer"].append(name)
        if fail_tokenizer:
            raise RuntimeError("tokenizer unavailable")
        return tokenizer

    open_clip = ModuleType("open_clip")
    open_clip.create_model_and_transforms = create_model_and_transforms
    open_clip.get_tokenizer = get_tokenizer
    monkeypatch.setitem(sys.modules, "open_clip", open_clip)
    return calls, model, preprocess, tokenizer


def test_load_clip_loads_model_and_caches_components(monkeypatch):
    calls, model, preprocess, tokenizer = fake_open_clip(monkeypatch)

    assert clip_model._model is None
    assert calls["create"] == []  # Importing the module does not load CLIP.

    assert clip_model.load_clip() is True

    assert clip_model._model is model
    assert clip_model._preprocess is preprocess
    assert clip_model._tokenizer is tokenizer
    assert calls == {
        "create": [(clip_model.MODEL_NAME, clip_model.PRETRAINED)],
        "eval": 1,
        "tokenizer": [clip_model.MODEL_NAME],
    }

    # The expensive model creation and setup happen only once per process.
    assert clip_model.load_clip() is True
    assert calls["create"] == [(clip_model.MODEL_NAME, clip_model.PRETRAINED)]
    assert calls["eval"] == 1
    assert calls["tokenizer"] == [clip_model.MODEL_NAME]


def test_load_clip_caches_failure_without_retrying(monkeypatch):
    calls, _, _, _ = fake_open_clip(monkeypatch, fail_tokenizer=True)

    assert clip_model.load_clip() is False
    assert clip_model._load_failed is True
    assert clip_model._model is None

    # A failed load is also remembered, avoiding repeated expensive attempts.
    assert clip_model.load_clip() is False
    assert len(calls["create"]) == 1
    assert calls["eval"] == 1
    assert calls["tokenizer"] == [clip_model.MODEL_NAME]


def test_backend_exposes_model_id():
    assert clip_model.MODEL_ID == f"{clip_model.MODEL_NAME}:{clip_model.PRETRAINED}"
    assert clip_model.backend.model_name == clip_model.MODEL_ID


def test_encode_texts_normalizes_vectors_and_returns_2d_numpy(monkeypatch):
    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        def norm(self, dim=-1, keepdim=True):
            return FakeTensor(np.linalg.norm(self.array, axis=dim, keepdims=keepdim))

        def __truediv__(self, other):
            return FakeTensor(self.array / other.array)

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    seen_tokens = []
    calls, model, preprocess, _ = fake_open_clip(monkeypatch)
    model.encode_text = lambda tokens: FakeTensor([[3.0, 4.0, 0.0, 0.0]])
    monkeypatch.setattr(
        sys.modules["open_clip"],
        "get_tokenizer",
        lambda name: (lambda texts: seen_tokens.append(list(texts)) or texts),
    )

    fake_torch = ModuleType("torch")
    fake_torch.no_grad = nullcontext
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    out = clip_model.CLIPBackend().encode_texts(["desert"])

    assert seen_tokens == [["desert"]]
    assert out.shape == (1, 4)
    assert out.dtype == np.float32
    assert np.linalg.norm(out, axis=1) == pytest.approx([1.0])
    assert np.allclose(out[0], [0.6, 0.8, 0.0, 0.0])


def test_load_clip_is_thread_safe_under_concurrent_race(monkeypatch):
    calls, _, _, _ = fake_open_clip(monkeypatch)
    orig_create = sys.modules["open_clip"].create_model_and_transforms

    def slow_create(name, *, pretrained):
        time.sleep(0.05)
        return orig_create(name, pretrained=pretrained)

    monkeypatch.setattr(sys.modules["open_clip"], "create_model_and_transforms", slow_create)

    barrier = threading.Barrier(2)
    results = []

    def worker():
        barrier.wait(timeout=2.0)
        results.append(clip_model.load_clip())

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert results == [True, True]
    assert len(calls["create"]) == 1
    assert calls["eval"] == 1
    assert len(calls["tokenizer"]) == 1


def test_load_clip_blocks_second_thread_and_caches_failure_cleanly(monkeypatch):
    calls, _, _, _ = fake_open_clip(monkeypatch, fail_tokenizer=True)
    orig_create = sys.modules["open_clip"].create_model_and_transforms
    entered = threading.Event()
    release = threading.Event()

    def gated_create(name, *, pretrained):
        entered.set()
        assert release.wait(timeout=2.0)
        return orig_create(name, pretrained=pretrained)

    monkeypatch.setattr(sys.modules["open_clip"], "create_model_and_transforms", gated_create)

    results = []
    t2_done = threading.Event()

    t1 = threading.Thread(target=lambda: results.append(clip_model.load_clip()))
    t1.start()
    assert entered.wait(timeout=2.0)

    def second_worker():
        results.append(clip_model.load_clip())
        t2_done.set()

    t2 = threading.Thread(target=second_worker)
    t2.start()

    # Waiter must remain blocked on _load_lock until the first load completes.
    assert not t2_done.wait(timeout=0.05)
    release.set()

    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert results == [False, False]
    assert len(calls["create"]) == 1
    assert clip_model._load_failed is True
    assert clip_model._model is None
    assert clip_model._preprocess is None
