import logging
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from helpers import E, FakeBackend, TEXT
from sortie.core import movelog
import sortie.core.backfill as backfill_mod
from sortie.core.backfill import BackfillProgress, run_backfill, start_backfill_thread
from sortie.core.content_classifier import clip_model, document, image, text_model
from sortie.core.content_classifier.dispatch import classify_content
from sortie.core.search import search


class TrackingBackend(FakeBackend):
    def __init__(self, text_vecs, image_vec, *, loaded=True):
        super().__init__(text_vecs, image_vec, loaded=loaded)
        self.ensure_calls = 0
        self.image_calls = 0

    def ensure_loaded(self):
        self.ensure_calls += 1
        return super().ensure_loaded()

    def encode_image(self, img):
        self.image_calls += 1
        return super().encode_image(img)


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    db_file = tmp_path / "movelog.db"
    monkeypatch.setattr(movelog, "data_path", lambda filename: db_file)
    return db_file


def _write_jpeg(path, color=(10, 20, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)
    return path


def _write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _patch_backends(monkeypatch, *, doc_text="report content long enough to pass minimum length threshold"):
    img_backend = TrackingBackend(TEXT, E[0])
    doc_backend = TrackingBackend({**TEXT, doc_text: E[2]}, None)
    monkeypatch.setattr(clip_model, "backend", img_backend)
    monkeypatch.setattr(text_model, "backend", doc_backend)
    return img_backend, doc_backend


def test_backfill_embeds_missing_files_and_is_idempotent_on_second_run(tmp_path, monkeypatch):
    watch_dir = tmp_path / "WatchFolder"
    doc_text = "quarterly report details exceeding fifty characters so extraction succeeds cleanly"
    img = _write_jpeg(watch_dir / "Images" / "animal" / "cat.jpg")
    doc = _write_text(watch_dir / "Documents" / "notes.txt", doc_text)
    img_backend, doc_backend = _patch_backends(monkeypatch, doc_text=doc_text)

    first = run_backfill(watch_dir)

    assert first.snapshot() == {
        "total": 2,
        "done": 2,
        "embedded": 2,
        "skipped": 0,
        "failed": 0,
        "already_indexed": 0,
        "stopped": False,
        "finished": True,
        "error": None,
    }
    assert img_backend.ensure_calls >= 1
    assert doc_backend.ensure_calls >= 1
    assert len(movelog.get_all_embeddings(clip_model.MODEL_ID)) == 1
    assert len(movelog.get_all_embeddings(text_model.MODEL_ID)) == 1

    # Confirm backfilled rows are immediately found by search().
    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend({**TEXT, "desert": E[2]}, None))
    assert [r.path for r in search("desert", k=5)["images"]] == [str(img.resolve())]
    assert [r.path for r in search("desert", k=5)["documents"]] == [str(doc.resolve())]

    # Second pass using unnormalized/case-varied path string must skip everything without loading models.
    img_backend2, doc_backend2 = _patch_backends(monkeypatch, doc_text=doc_text)
    alt_watch = str(watch_dir).lower() + "/."
    second = run_backfill(alt_watch)

    assert second.snapshot() == {
        "total": 0,
        "done": 0,
        "embedded": 0,
        "skipped": 0,
        "failed": 0,
        "already_indexed": 2,
        "stopped": False,
        "finished": True,
        "error": None,
    }
    assert img_backend2.ensure_calls == 0
    assert doc_backend2.ensure_calls == 0


def test_backfill_nothing_missing_skips_ensure_loaded(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    img = _write_jpeg(watch_dir / "Images" / "already.jpg")
    movelog.store_embedding(str(img.resolve()), E[0], clip_model.MODEL_ID, "image")

    img_backend, doc_backend = _patch_backends(monkeypatch)
    progress = run_backfill(watch_dir)

    assert progress.embedded == 0
    assert progress.already_indexed == 1
    assert img_backend.ensure_calls == 0
    assert doc_backend.ensure_calls == 0


def test_backfill_reembeds_old_model_and_replaces_existing_row(tmp_path, monkeypatch, fresh_db):
    watch_dir = tmp_path / "watch"
    img = _write_jpeg(watch_dir / "Images" / "photo.jpg")
    old_vec = E[3]
    movelog.store_embedding(str(img.resolve()), old_vec, "old-clip-model:v1", "image")

    img_backend, doc_backend = _patch_backends(monkeypatch)
    progress = run_backfill(watch_dir)

    assert progress.embedded == 1
    assert progress.already_indexed == 0
    assert img_backend.ensure_calls >= 1
    assert doc_backend.ensure_calls == 0

    conn = sqlite3.connect(str(fresh_db))
    try:
        rows = conn.execute("SELECT file_path, model_name FROM embeddings").fetchall()
    finally:
        conn.close()

    assert rows == [(str(img.resolve()), clip_model.MODEL_ID)]
    stored = movelog.get_all_embeddings(clip_model.MODEL_ID)
    assert len(stored) == 1
    assert np.allclose(stored[0]["embedding"], E[0])


def test_backfill_skips_corrupt_image_and_unreadable_doc_without_aborting(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    corrupt_img = watch_dir / "Images" / "corrupt.jpg"
    corrupt_img.parent.mkdir(parents=True, exist_ok=True)
    corrupt_img.write_bytes(b"not a valid jpeg")
    good_img = _write_jpeg(watch_dir / "Images" / "good.jpg")

    # Under MIN_CHARS=50 -> extract_text returns None (same path as a scanned PDF).
    scanned_like_doc = _write_text(watch_dir / "Documents" / "too_short.txt", "tiny")
    doc_text = "valid document content long enough to be extracted and embedded cleanly"
    good_doc = _write_text(watch_dir / "Documents" / "good.txt", doc_text)

    hashed_paths = []
    real_hash = backfill_mod.compute_file_hash

    def spy_hash(path):
        hashed_paths.append(Path(path).resolve())
        return real_hash(path)

    monkeypatch.setattr(backfill_mod, "compute_file_hash", spy_hash)
    _patch_backends(monkeypatch, doc_text=doc_text)
    progress = run_backfill(watch_dir)

    assert progress.total == 4
    assert progress.done == 4
    assert progress.embedded == 2
    assert progress.failed == 1
    assert progress.skipped == 1
    assert set(hashed_paths) == {good_img.resolve(), good_doc.resolve()}

    indexed_imgs = [r["file_path"] for r in movelog.get_all_embeddings(clip_model.MODEL_ID)]
    indexed_docs = [r["file_path"] for r in movelog.get_all_embeddings(text_model.MODEL_ID)]
    assert indexed_imgs == [str(good_img.resolve())]
    assert indexed_docs == [str(good_doc.resolve())]
    assert str(scanned_like_doc.resolve()) not in indexed_docs


def test_backfill_ignores_duplicates_and_unsupported_extensions_but_includes_needs_review(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    needs_review = _write_jpeg(watch_dir / "Images" / "Needs Review" / "uncertain.jpg")
    _write_jpeg(watch_dir / "Images" / "GIFs" / "anim.gif")
    _write_text(watch_dir / "Images" / "Vector" / "logo.svg", "<svg></svg>")
    _write_jpeg(watch_dir / "Duplicates" / "dup.jpg")
    _write_jpeg(watch_dir / "unsorted_root.jpg")

    img_backend, doc_backend = _patch_backends(monkeypatch)
    progress = run_backfill(watch_dir)

    assert progress.embedded == 1
    assert doc_backend.ensure_calls == 0
    assert img_backend.image_calls == 1
    rows = movelog.get_all_embeddings(clip_model.MODEL_ID)
    assert [r["file_path"] for r in rows] == [str(needs_review.resolve())]


def test_backfill_skips_file_deleted_between_walk_and_embed(tmp_path, monkeypatch):
    import sortie.core.backfill as backfill_mod

    watch_dir = tmp_path / "watch"
    vanished = _write_jpeg(watch_dir / "Images" / "a_vanished.jpg", color=(1, 2, 3))
    survivor = _write_jpeg(watch_dir / "Images" / "b_survivor.jpg", color=(4, 5, 6))

    real_hash = backfill_mod.compute_file_hash

    def unlink_on_vanished(path):
        if Path(path).resolve() == vanished.resolve():
            Path(path).unlink()
        return real_hash(path)

    monkeypatch.setattr(backfill_mod, "compute_file_hash", unlink_on_vanished)
    _patch_backends(monkeypatch)

    progress = run_backfill(watch_dir)

    assert progress.total == 2
    assert progress.done == 2
    assert progress.skipped == 1
    assert progress.failed == 0
    assert progress.embedded == 1
    rows = movelog.get_all_embeddings(clip_model.MODEL_ID)
    assert [r["file_path"] for r in rows] == [str(survivor.resolve())]


def test_start_backfill_thread_executes_in_background(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    _write_jpeg(watch_dir / "Images" / "bg.jpg")
    _patch_backends(monkeypatch)

    prog = BackfillProgress()
    thread, returned_prog = start_backfill_thread(watch_dir, progress=prog)
    thread.join(timeout=5.0)

    assert returned_prog is prog
    assert not thread.is_alive()
    assert prog.embedded == 1
    assert len(movelog.get_all_embeddings(clip_model.MODEL_ID)) == 1


def test_backfill_isolates_unavailable_backend_across_modalities(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    _write_jpeg(watch_dir / "Images" / "photo.jpg")
    doc_text = "valid document content long enough to be extracted and embedded cleanly"
    doc = _write_text(watch_dir / "Documents" / "doc.txt", doc_text)

    img_backend = TrackingBackend(TEXT, E[0], loaded=False)
    doc_backend = TrackingBackend({**TEXT, doc_text: E[2]}, None, loaded=True)
    monkeypatch.setattr(clip_model, "backend", img_backend)
    monkeypatch.setattr(text_model, "backend", doc_backend)

    progress = run_backfill(watch_dir)

    assert progress.failed == 1
    assert progress.embedded == 1
    assert progress.done == 2
    assert movelog.get_all_embeddings(clip_model.MODEL_ID) == []
    assert [r["file_path"] for r in movelog.get_all_embeddings(text_model.MODEL_ID)] == [str(doc.resolve())]


def test_backfill_scan_failure_marks_progress_finished_and_logs(tmp_path, monkeypatch, caplog):
    watch_dir = tmp_path / "watch"
    _write_jpeg(watch_dir / "Images" / "photo.jpg")

    def broken_index_lookup(model_name):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(backfill_mod, "_indexed_paths", broken_index_lookup)

    with caplog.at_level(logging.ERROR):
        thread, prog = start_backfill_thread(watch_dir)
        thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert prog.finished is True
    assert prog.error == "database is locked"
    assert prog.snapshot()["finished"] is True
    assert prog.snapshot()["error"] == "database is locked"
    assert "database is locked" in caplog.text


def test_start_backfill_thread_reuses_active_worker_and_allows_rerun(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    _write_jpeg(watch_dir / "Images" / "photo.jpg")

    started = threading.Event()
    release = threading.Event()

    class BlockingImageBackend(TrackingBackend):
        def encode_image(self, img):
            started.set()
            assert release.wait(timeout=2.0)
            return super().encode_image(img)

    img_backend = BlockingImageBackend(TEXT, E[0])
    doc_backend = TrackingBackend(TEXT, None)
    monkeypatch.setattr(clip_model, "backend", img_backend)
    monkeypatch.setattr(text_model, "backend", doc_backend)

    # Clear any prior module-level worker reference before racing two calls.
    monkeypatch.setattr(backfill_mod, "_active_thread", None)
    monkeypatch.setattr(backfill_mod, "_active_progress", None)

    t1, p1 = start_backfill_thread(watch_dir)
    assert started.wait(timeout=2.0)

    t2, p2 = start_backfill_thread(watch_dir)
    assert t2 is t1
    assert p2 is p1

    release.set()
    t1.join(timeout=5.0)

    assert p1.finished is True
    assert p1.embedded == 1
    assert img_backend.image_calls == 1

    # Once finished, a subsequent call starts a fresh backfill run.
    t3, p3 = start_backfill_thread(watch_dir)
    assert t3 is not t1
    assert p3 is not p1
    t3.join(timeout=5.0)
    assert p3.finished is True
    assert p3.already_indexed == 1
    assert p3.embedded == 0


def test_run_backfill_stops_cleanly_on_stop_event(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    _write_jpeg(watch_dir / "Images" / "one.jpg", color=(1, 2, 3))
    _write_jpeg(watch_dir / "Images" / "two.jpg", color=(4, 5, 6))
    stop_event = threading.Event()

    class StoppingBackend(TrackingBackend):
        def encode_image(self, img):
            stop_event.set()
            return super().encode_image(img)

    monkeypatch.setattr(clip_model, "backend", StoppingBackend(TEXT, E[0]))
    monkeypatch.setattr(text_model, "backend", TrackingBackend(TEXT, None))

    prog = run_backfill(watch_dir, stop_event=stop_event)

    assert prog.stopped is True
    assert prog.finished is True
    assert prog.embedded == 1
    assert prog.done == 1


def test_backfill_and_classifier_produce_identical_vectors_for_rgba_and_doc(tmp_path, monkeypatch):
    watch_dir = tmp_path / "watch"
    rgba_png = watch_dir / "Images" / "alpha.png"
    rgba_png.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (8, 8), color=(10, 20, 30, 128)).save(rgba_png)

    raw_doc = (
        "  Quarterly   report   summary\n\n"
        "with   irregular spacing across lines exceeding fifty characters cleanly.  "
    )
    doc_file = _write_text(watch_dir / "Documents" / "report.txt", raw_doc)

    class DeterministicImageBackend(TrackingBackend):
        def encode_image(self, img):
            rgb = img.convert("RGB")
            total = float(sum(rgb.tobytes()[:3]))
            vec = np.array([total, 1.0, 0.0, 0.0], dtype=np.float32)
            return vec / np.linalg.norm(vec)

    class DeterministicTextBackend(TrackingBackend):
        def encode_texts(self, texts):
            rows = []
            for t in texts:
                vec = np.array([float(len(t)), float(t.count(" ")), 1.0, 0.0], dtype=np.float32)
                rows.append(vec / np.linalg.norm(vec))
            return np.stack(rows)

    img_backend = DeterministicImageBackend({"screenshot": E[0]}, None)
    doc_backend = DeterministicTextBackend({}, None)
    monkeypatch.setattr(image, "backend", img_backend)
    monkeypatch.setattr(clip_model, "backend", img_backend)
    monkeypatch.setattr(document, "backend", doc_backend)
    monkeypatch.setattr(text_model, "backend", doc_backend)

    tree = NS(children={
        "Images": NS(children={"shots": NS(name="shots", prompts=["screenshot"])}),
        "Documents": NS(children={"reports": NS(name="reports", prompts=["report"])}),
    })

    watcher_img_vec = classify_content(rgba_png, "Images", tree).embedding
    watcher_doc_vec = classify_content(doc_file, "Documents", tree).embedding

    prog = run_backfill(watch_dir)
    assert prog.embedded == 2
    assert prog.stopped is False

    backfill_img_vec = movelog.get_all_embeddings(clip_model.MODEL_ID)[0]["embedding"]
    backfill_doc_vec = movelog.get_all_embeddings(text_model.MODEL_ID)[0]["embedding"]

    assert np.array_equal(watcher_img_vec, backfill_img_vec)
    assert np.array_equal(watcher_doc_vec, backfill_doc_vec)
    assert np.linalg.norm(backfill_img_vec) == pytest.approx(1.0)
    assert np.linalg.norm(backfill_doc_vec) == pytest.approx(1.0)
