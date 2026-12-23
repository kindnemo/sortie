import ast
import logging
from pathlib import Path
import sqlite3
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from helpers import E, FakeBackend, TEXT
from sortie.core import movelog
from sortie.core.content_classifier import clip_model, document, image, text_model
from sortie.core.content_classifier.dispatch import classify_content
from sortie.core.search import (
    DOC_SEARCH_MIN_SCORE,
    IMAGE_SEARCH_MIN_SCORE,
    SearchResult,
    encode_query,
    load_embeddings,
    rank,
    search,
)

EMBEDDINGS_DDL = """
CREATE TABLE embeddings(
    id integer PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE,
    file_hash TEXT,
    model_name TEXT,
    modality TEXT,
    embedding BLOB,
    created_at TEXT
)
"""


@pytest.fixture
def db():
    """In-memory SQLite connection using the real embeddings table schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute(EMBEDDINGS_DDL)
    yield conn
    conn.close()


def _insert_row(conn, file_path, model_name, blob, modality="image", file_hash="h"):
    conn.execute(
        """
        INSERT INTO embeddings (file_path, file_hash, model_name, modality, embedding, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (file_path, file_hash, model_name, modality, blob, "2026-01-01T00:00:00"),
    )


def test_load_embeddings_filters_model_and_round_trips_exact_vectors(db):
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 0.6, 0.8, 0.0], dtype=np.float32)
    v_other = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    # Same dimension across both models confirms rows are never mixed across models.
    _insert_row(db, "/sorted/a.jpg", "model-a", v1.tobytes())
    _insert_row(db, "/sorted/other.jpg", "model-b", v_other.tobytes())
    _insert_row(db, "/sorted/b.jpg", "model-a", v2.tobytes())

    matrix, paths = load_embeddings(db, "model-a")

    assert paths == ["/sorted/a.jpg", "/sorted/b.jpg"]
    assert matrix.shape == (2, 4)
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix, np.stack([v1, v2]))
    assert matrix.flags.writeable


def test_load_embeddings_empty_and_unknown_model_return_empty_2d_array(db):
    matrix_empty, paths_empty = load_embeddings(db, "model-a")
    assert paths_empty == []
    assert matrix_empty.ndim == 2
    assert matrix_empty.shape == (0, 0)
    assert matrix_empty.dtype == np.float32

    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _insert_row(db, "/sorted/a.jpg", "model-a", vec.tobytes())

    matrix_unknown, paths_unknown = load_embeddings(db, "unknown-model")
    assert paths_unknown == []
    assert matrix_unknown.ndim == 2
    assert matrix_unknown.shape == (0, 0)
    assert matrix_unknown.dtype == np.float32

    matrix_known_dim, paths_known_dim = load_embeddings(db, "unknown-model", expected_dim=4)
    assert paths_known_dim == []
    assert matrix_known_dim.shape == (0, 4)
    assert matrix_known_dim.dtype == np.float32


def test_load_embeddings_works_with_sqlite_row_factory(db):
    db.row_factory = sqlite3.Row
    vec = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    _insert_row(db, "/sorted/row.jpg", "model-a", vec.tobytes())

    matrix, paths = load_embeddings(db, "model-a")

    assert paths == ["/sorted/row.jpg"]
    assert np.array_equal(matrix, np.stack([vec]))


def test_load_embeddings_filters_by_model_name_regardless_of_modality(db):
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    _insert_row(db, "/sorted/a.jpg", "shared-model", v1.tobytes(), modality="image")
    _insert_row(db, "/sorted/a.pdf", "shared-model", v2.tobytes(), modality="document")

    matrix, paths = load_embeddings(db, "shared-model")

    assert paths == ["/sorted/a.jpg", "/sorted/a.pdf"]
    assert np.array_equal(matrix, np.stack([v1, v2]))


def test_load_embeddings_skips_and_logs_wrong_length_even_when_first(db, caplog):
    bad = np.array([1.0, 2.0], dtype=np.float32)
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    _insert_row(db, "/sorted/bad_first.jpg", "model-a", bad.tobytes())
    _insert_row(db, "/sorted/ok1.jpg", "model-a", v1.tobytes())
    _insert_row(db, "/sorted/ok2.jpg", "model-a", v2.tobytes())

    with caplog.at_level(logging.WARNING):
        matrix, paths = load_embeddings(db, "model-a")

    assert paths == ["/sorted/ok1.jpg", "/sorted/ok2.jpg"]
    assert matrix.shape == (2, 4)
    assert np.array_equal(matrix, np.stack([v1, v2]))
    assert "/sorted/bad_first.jpg" in caplog.text


def test_load_embeddings_skips_all_rows_when_none_match_expected_dim(db, caplog):
    bad = np.array([1.0, 2.0], dtype=np.float32)
    _insert_row(db, "/sorted/bad.jpg", "model-a", bad.tobytes())

    with caplog.at_level(logging.WARNING):
        matrix, paths = load_embeddings(db, "model-a", expected_dim=4)

    assert paths == []
    assert matrix.shape == (0, 4)
    assert matrix.dtype == np.float32
    assert "/sorted/bad.jpg" in caplog.text


@pytest.mark.parametrize(
    ("bad_path", "bad_blob"),
    [
        ("/sorted/none.jpg", None),
        ("/sorted/empty.jpg", b""),
        ("/sorted/truncated.jpg", b"abc"),
        ("/sorted/nan.jpg", np.array([1.0, np.nan, 0.0, 0.0], dtype=np.float32).tobytes()),
        ("/sorted/inf.jpg", np.array([1.0, np.inf, 0.0, 0.0], dtype=np.float32).tobytes()),
    ],
)
def test_load_embeddings_skips_and_logs_corrupt_or_nonfinite_blobs(db, caplog, bad_path, bad_blob):
    good = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _insert_row(db, bad_path, "model-a", bad_blob)
    _insert_row(db, "/sorted/good.jpg", "model-a", good.tobytes())

    with caplog.at_level(logging.WARNING):
        matrix, paths = load_embeddings(db, "model-a")

    assert paths == ["/sorted/good.jpg"]
    assert matrix.shape == (1, 4)
    assert np.array_equal(matrix, np.stack([good]))
    assert bad_path in caplog.text


# ---------- Step 2: rank ----------

def test_rank_self_match_places_exact_row_first():
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((5, 16)).astype(np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)

    paths = [f"/sorted/file_{i}.jpg" for i in range(5)]
    results = rank(vecs[2], vecs, paths, k=3)

    assert len(results) == 3
    assert results[0][0] == paths[2]
    assert results[0][1] == pytest.approx(1.0)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_rank_known_ordering_and_python_float_scores():
    matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )
    paths = ["/a.jpg", "/b.jpg", "/c.jpg"]
    query = np.array([0.8, 0.6], dtype=np.float32)

    results = rank(query, matrix, paths, k=3)

    assert [p for p, _ in results] == ["/c.jpg", "/a.jpg", "/b.jpg"]
    assert [s for _, s in results] == pytest.approx([0.96, 0.8, 0.6])
    assert all(type(s) is float for _, s in results)

    top2 = rank(query, matrix, paths, k=2)
    assert [p for p, _ in top2] == ["/c.jpg", "/a.jpg"]


def test_rank_k_larger_than_n_returns_all_sorted():
    matrix = np.eye(3, dtype=np.float32)
    paths = ["/0.jpg", "/1.jpg", "/2.jpg"]
    query = np.array([0.2, 0.9, 0.4], dtype=np.float32)
    query /= np.linalg.norm(query)

    results = rank(query, matrix, paths, k=10)

    assert [p for p, _ in results] == ["/1.jpg", "/2.jpg", "/0.jpg"]
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4)])
def test_rank_empty_matrix_returns_empty_list(shape):
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    empty = np.empty(shape, dtype=np.float32)

    assert rank(query, empty, [], k=5) == []


@pytest.mark.parametrize("k", [0, -1, -5])
def test_rank_non_positive_k_returns_empty_list(k):
    matrix = np.eye(3, dtype=np.float32)
    paths = ["/0.jpg", "/1.jpg", "/2.jpg"]
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    assert rank(query, matrix, paths, k=k) == []


def test_rank_rejects_mismatched_paths_length():
    matrix = np.eye(2, dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="length"):
        rank(query, matrix, ["/only_one.jpg"], k=2)

    with pytest.raises(ValueError, match="length"):
        rank(query, matrix, ["/only_one.jpg"], k=0)


def test_rank_rejects_wrong_dimensions_and_ranks():
    matrix = np.eye(2, 4, dtype=np.float32)
    paths = ["/a.jpg", "/b.jpg"]

    with pytest.raises(ValueError, match="dim"):
        rank(np.array([1.0, 0.0, 0.0], dtype=np.float32), matrix, paths, k=2)

    with pytest.raises(ValueError, match="1D"):
        rank(np.ones((1, 4), dtype=np.float32), matrix, paths, k=2)

    with pytest.raises(ValueError, match="2D"):
        rank(np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32), paths, k=2)


def test_load_embeddings_and_rank_end_to_end(db):
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 0.6, 0.8, 0.0], dtype=np.float32)
    v_other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    _insert_row(db, "/sorted/a.jpg", "model-a", v1.tobytes())
    _insert_row(db, "/sorted/b.jpg", "model-a", v2.tobytes())
    _insert_row(db, "/sorted/other.jpg", "model-b", v_other.tobytes())

    matrix, paths = load_embeddings(db, "model-a")
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert rank(v2, matrix, paths, k=5) == [
        ("/sorted/b.jpg", pytest.approx(1.0)),
        ("/sorted/a.jpg", pytest.approx(0.0)),
    ]

    empty_matrix, empty_paths = load_embeddings(db, "missing")
    assert rank(v2, empty_matrix, empty_paths, k=5) == []


def test_load_embeddings_preserves_unit_norms_and_exposes_unnormalized_rows(tmp_path, monkeypatch, db):
    db_file = tmp_path / "movelog.db"
    monkeypatch.setattr(movelog, "data_path", lambda filename: db_file)

    rng = np.random.default_rng(7)
    unit_vecs = rng.standard_normal((3, 8)).astype(np.float32)
    unit_vecs = unit_vecs / np.linalg.norm(unit_vecs, axis=1, keepdims=True)
    for i, vec in enumerate(unit_vecs):
        movelog.store_embedding(f"/sorted/{i}.jpg", vec, "model-a", "image", file_hash=f"h{i}")

    conn = movelog._connect()
    try:
        matrix, _ = load_embeddings(conn, "model-a")
    finally:
        conn.close()

    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)

    # Confirm an un-normalized row in SQLite is surfaced by norm check rather than hidden.
    stale = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _insert_row(db, "/sorted/stale.jpg", "model-old", stale.tobytes())
    stale_matrix, _ = load_embeddings(db, "model-old")
    assert not np.allclose(np.linalg.norm(stale_matrix, axis=1), 1.0)
    assert np.linalg.norm(stale_matrix, axis=1) == pytest.approx([2.0])


# ---------- Step 3: encode_query ----------

def test_encode_query_returns_1d_float32_unit_vector():
    fake = FakeBackend(TEXT, None)

    vec = encode_query(fake, "desert")

    assert vec is not None
    assert vec.ndim == 1
    assert vec.shape == (4,)
    assert vec.dtype == np.float32
    assert np.allclose(vec, TEXT["desert"])
    assert np.linalg.norm(vec) == pytest.approx(1.0)
    assert fake.text_calls == 1


def test_encode_query_passes_query_string_untouched():
    seen = []

    class RecordingBackend(FakeBackend):
        def encode_texts(self, texts):
            seen.append(list(texts))
            return super().encode_texts(texts)

    fake = RecordingBackend({"  desert  ": E[0]}, None)

    vec = encode_query(fake, "  desert  ")

    assert seen == [["  desert  "]]
    assert np.allclose(vec, E[0])


@pytest.mark.parametrize("bad_query", ["", " ", "   ", "\t\n", None])
def test_encode_query_empty_or_non_string_skips_backend(bad_query):
    class TrackingBackend(FakeBackend):
        def __init__(self):
            super().__init__(TEXT, None, loaded=True)
            self.ensure_calls = 0

        def ensure_loaded(self):
            self.ensure_calls += 1
            return super().ensure_loaded()

    fake = TrackingBackend()

    assert encode_query(fake, bad_query) is None
    assert fake.ensure_calls == 0
    assert fake.text_calls == 0


def test_encode_query_returns_none_when_backend_unavailable():
    fake = FakeBackend(TEXT, None, loaded=False)

    assert encode_query(fake, "desert") is None
    assert fake.text_calls == 0


@pytest.mark.parametrize("bad_shape", [(4,), (2, 4)])
def test_encode_query_rejects_non_single_row_output(bad_shape):
    class BadShapeBackend(FakeBackend):
        def encode_texts(self, texts):
            return np.ones(bad_shape, dtype=np.float32)

    fake = BadShapeBackend({}, None)

    with pytest.raises(ValueError, match="shape"):
        encode_query(fake, "desert")


def test_encode_query_integrates_with_load_embeddings_and_rank(db):
    _insert_row(db, "/sorted/desert.jpg", "model-a", E[0].tobytes())
    _insert_row(db, "/sorted/meme.jpg", "model-a", E[1].tobytes())

    fake = FakeBackend(TEXT, None)
    query_vec = encode_query(fake, "meme")
    matrix, paths = load_embeddings(db, "model-a", expected_dim=query_vec.shape[0])

    assert rank(query_vec, matrix, paths, k=2) == [
        ("/sorted/meme.jpg", pytest.approx(1.0)),
        ("/sorted/desert.jpg", pytest.approx(0.0)),
    ]


# ---------- Step 4: search ----------

def _touch_files(tmp_path, names):
    paths = {}
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("data")
        paths[name] = str(p)
    return paths


def test_search_returns_grouped_results_sorted_by_score(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["a.jpg", "b.jpg", "doc1.pdf", "doc2.pdf"])
    v_diag = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)

    _insert_row(db, files["a.jpg"], clip_model.MODEL_ID, E[1].tobytes(), modality="image")
    _insert_row(db, files["b.jpg"], clip_model.MODEL_ID, E[0].tobytes(), modality="image")
    _insert_row(db, files["doc1.pdf"], text_model.MODEL_ID, v_diag.tobytes(), modality="document")
    _insert_row(db, files["doc2.pdf"], text_model.MODEL_ID, E[0].tobytes(), modality="document")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    out = search("desert", k=2, conn=db)

    assert set(out) == {"images", "documents"}
    assert out["images"] == [
        SearchResult(path=files["b.jpg"], modality="image", score=pytest.approx(1.0)),
        SearchResult(path=files["a.jpg"], modality="image", score=pytest.approx(0.0)),
    ]
    assert out["documents"] == [
        SearchResult(path=files["doc2.pdf"], modality="document", score=pytest.approx(1.0)),
        SearchResult(path=files["doc1.pdf"], modality="document", score=pytest.approx(0.8)),
    ]


def test_search_drops_missing_files_without_losing_k_or_deleting_rows(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["second.jpg", "third.jpg"])
    missing = str(tmp_path / "deleted.jpg")
    folder = tmp_path / "subdir"
    folder.mkdir()

    v_second = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    v_third = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)

    _insert_row(db, missing, clip_model.MODEL_ID, E[0].tobytes(), modality="image")
    _insert_row(db, str(folder), clip_model.MODEL_ID, E[0].tobytes(), modality="image")
    _insert_row(db, files["second.jpg"], clip_model.MODEL_ID, v_second.tobytes(), modality="image")
    _insert_row(db, files["third.jpg"], clip_model.MODEL_ID, v_third.tobytes(), modality="image")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    out = search("desert", k=2, conn=db)

    assert out["images"] == [
        SearchResult(path=files["second.jpg"], modality="image", score=pytest.approx(0.8)),
        SearchResult(path=files["third.jpg"], modality="image", score=pytest.approx(0.6)),
    ]
    # Search must remain read-only and leave stale rows in SQLite untouched.
    row_count = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    assert row_count == 4


def test_search_isolates_unloaded_backend(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["a.jpg", "a.pdf"])
    _insert_row(db, files["a.jpg"], clip_model.MODEL_ID, E[0].tobytes(), modality="image")
    _insert_row(db, files["a.pdf"], text_model.MODEL_ID, E[0].tobytes(), modality="document")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None, loaded=False))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None, loaded=True))

    out = search("desert", k=5, conn=db)

    assert out["images"] == []
    assert out["documents"] == [
        SearchResult(path=files["a.pdf"], modality="document", score=pytest.approx(1.0)),
    ]


def test_search_isolates_and_logs_backend_exception(db, tmp_path, monkeypatch, caplog):
    files = _touch_files(tmp_path, ["a.jpg", "a.pdf"])
    _insert_row(db, files["a.jpg"], clip_model.MODEL_ID, E[0].tobytes(), modality="image")
    _insert_row(db, files["a.pdf"], text_model.MODEL_ID, E[0].tobytes(), modality="document")

    class ExplodingBackend(FakeBackend):
        def encode_texts(self, texts):
            raise RuntimeError("encoder crashed")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", ExplodingBackend(TEXT, None))

    with caplog.at_level(logging.ERROR):
        out = search("desert", k=5, conn=db)

    assert out["images"] == [
        SearchResult(path=files["a.jpg"], modality="image", score=pytest.approx(1.0)),
    ]
    assert out["documents"] == []
    assert "documents" in caplog.text
    assert "encoder crashed" in caplog.text


def test_search_skips_backends_on_empty_db_bad_queries_and_non_positive_k(db, tmp_path, monkeypatch):
    class TrackingBackend(FakeBackend):
        def __init__(self):
            super().__init__(TEXT, None, loaded=True)
            self.ensure_calls = 0

        def ensure_loaded(self):
            self.ensure_calls += 1
            return True

    img_backend = TrackingBackend()
    doc_backend = TrackingBackend()
    monkeypatch.setattr(clip_model, "backend", img_backend)
    monkeypatch.setattr(text_model, "backend", doc_backend)

    # Zero indexed rows: neither model should be woken up.
    assert search("desert", k=5, conn=db) == {"images": [], "documents": []}
    assert img_backend.ensure_calls == 0
    assert doc_backend.ensure_calls == 0

    files = _touch_files(tmp_path, ["a.jpg"])
    _insert_row(db, files["a.jpg"], clip_model.MODEL_ID, E[0].tobytes(), modality="image")

    for bad_query, bad_k in [("", 5), ("   ", 5), (None, 5), ("desert", 0), ("desert", -2)]:
        assert search(bad_query, k=bad_k, conn=db) == {"images": [], "documents": []}

    assert img_backend.ensure_calls == 0
    assert doc_backend.ensure_calls == 0


def test_search_uses_query_dim_instead_of_stale_majority(db, tmp_path, monkeypatch, caplog):
    files = _touch_files(tmp_path, ["stale1.jpg", "stale2.jpg", "stale3.jpg", "fresh.jpg"])
    stale_vec = np.array([1.0, 0.0], dtype=np.float32)

    for name in ("stale1.jpg", "stale2.jpg", "stale3.jpg"):
        _insert_row(db, files[name], clip_model.MODEL_ID, stale_vec.tobytes(), modality="image")
    _insert_row(db, files["fresh.jpg"], clip_model.MODEL_ID, E[0].tobytes(), modality="image")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    with caplog.at_level(logging.WARNING):
        out = search("desert", k=5, conn=db)

    assert out["images"] == [
        SearchResult(path=files["fresh.jpg"], modality="image", score=pytest.approx(1.0)),
    ]
    assert out["documents"] == []
    assert "expected dim 4, got 2" in caplog.text


def test_search_opens_and_closes_movelog_when_conn_is_none(tmp_path, monkeypatch):
    db_file = tmp_path / "movelog.db"
    monkeypatch.setattr(movelog, "data_path", lambda filename: db_file)

    img = tmp_path / "desert.jpg"
    img.write_text("img")
    movelog.store_embedding(str(img), E[0], clip_model.MODEL_ID, "image", file_hash="h1")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    out = search("desert", k=5)

    assert out == {
        "images": [SearchResult(path=str(img), modality="image", score=pytest.approx(1.0))],
        "documents": [],
    }


def test_watcher_does_not_import_search():
    watcher_path = Path(__file__).resolve().parents[1] / "sortie" / "services" / "watcher.py"
    tree = ast.parse(watcher_path.read_text(encoding="utf-8"))

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)

    assert not any("search" in name for name in imported)


# ---------- Step 5: group-level gating & write-path consistency ----------

def _unit_vec_with_dot(target_score: float) -> np.ndarray:
    """Return a unit vector whose dot product with E[0] equals target_score."""
    return np.array([target_score, np.sqrt(1.0 - target_score ** 2), 0.0, 0.0], dtype=np.float32)


def test_search_hides_group_when_best_score_below_min(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["low_img.jpg", "ok_doc.pdf", "low_doc.pdf"])
    img_below = _unit_vec_with_dot(IMAGE_SEARCH_MIN_SCORE - 0.05)
    doc_above = _unit_vec_with_dot(DOC_SEARCH_MIN_SCORE + 0.05)
    doc_below = _unit_vec_with_dot(DOC_SEARCH_MIN_SCORE - 0.05)

    _insert_row(db, files["low_img.jpg"], clip_model.MODEL_ID, img_below.tobytes(), modality="image")
    _insert_row(db, files["ok_doc.pdf"], text_model.MODEL_ID, doc_above.tobytes(), modality="document")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    out = search("desert", k=5, conn=db)
    assert out["images"] == []
    assert out["documents"] == [
        SearchResult(path=files["ok_doc.pdf"], modality="document", score=pytest.approx(DOC_SEARCH_MIN_SCORE + 0.05)),
    ]

    db.execute("DELETE FROM embeddings WHERE file_path = ?", (files["ok_doc.pdf"],))
    _insert_row(db, files["low_doc.pdf"], text_model.MODEL_ID, doc_below.tobytes(), modality="document")

    out_low = search("desert", k=5, conn=db)
    assert out_low == {"images": [], "documents": []}


def test_search_keeps_tail_results_when_group_clears_min_score(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["top.jpg", "tail.jpg"])
    v_top = _unit_vec_with_dot(IMAGE_SEARCH_MIN_SCORE + 0.05)
    v_tail = E[1]  # score 0.0 < IMAGE_SEARCH_MIN_SCORE, kept because group passes

    _insert_row(db, files["top.jpg"], clip_model.MODEL_ID, v_top.tobytes(), modality="image")
    _insert_row(db, files["tail.jpg"], clip_model.MODEL_ID, v_tail.tobytes(), modality="image")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    out = search("desert", k=5, conn=db)

    assert out["images"] == [
        SearchResult(path=files["top.jpg"], modality="image", score=pytest.approx(IMAGE_SEARCH_MIN_SCORE + 0.05)),
        SearchResult(path=files["tail.jpg"], modality="image", score=pytest.approx(0.0)),
    ]


def test_search_checks_group_floor_after_dropping_missing_files(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["live_low.jpg"])
    missing_high = str(tmp_path / "deleted_high.jpg")
    v_low = _unit_vec_with_dot(IMAGE_SEARCH_MIN_SCORE - 0.10)

    _insert_row(db, missing_high, clip_model.MODEL_ID, E[0].tobytes(), modality="image")
    _insert_row(db, files["live_low.jpg"], clip_model.MODEL_ID, v_low.tobytes(), modality="image")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    # Deleted file scores 1.0, but live survivor is below floor so group must hide.
    assert search("desert", k=5, conn=db)["images"] == []


def test_search_min_scores_override_disables_gating(db, tmp_path, monkeypatch):
    files = _touch_files(tmp_path, ["low.jpg", "low.pdf"])
    v_low = _unit_vec_with_dot(0.10)

    _insert_row(db, files["low.jpg"], clip_model.MODEL_ID, v_low.tobytes(), modality="image")
    _insert_row(db, files["low.pdf"], text_model.MODEL_ID, v_low.tobytes(), modality="document")

    monkeypatch.setattr(clip_model, "backend", FakeBackend(TEXT, None))
    monkeypatch.setattr(text_model, "backend", FakeBackend(TEXT, None))

    assert search("desert", k=5, conn=db) == {"images": [], "documents": []}

    raw = search("desert", k=5, conn=db, min_scores={"images": None, "documents": None})
    assert raw == {
        "images": [SearchResult(path=files["low.jpg"], modality="image", score=pytest.approx(0.10))],
        "documents": [SearchResult(path=files["low.pdf"], modality="document", score=pytest.approx(0.10))],
    }


def test_classify_content_and_store_embedding_are_searchable(tmp_path, monkeypatch):
    db_file = tmp_path / "movelog.db"
    monkeypatch.setattr(movelog, "data_path", lambda filename: db_file)

    img_file = tmp_path / "sample.jpg"
    Image.new("RGB", (8, 8)).save(img_file)
    doc_file = tmp_path / "sample.txt"
    doc_file.write_text("report body text that is long enough to extract cleanly for testing purposes.")

    tree = NS(children={
        "Images": NS(children={"deserts": NS(name="deserts", prompts=["desert"])}),
        "Documents": NS(children={"reports": NS(name="reports", prompts=["report"])}),
    })

    img_backend = FakeBackend({**TEXT, "report": E[2]}, E[0])
    doc_backend = FakeBackend({**TEXT, "report": E[2], doc_file.read_text(): E[2]}, None)
    monkeypatch.setattr(image, "backend", img_backend)
    monkeypatch.setattr(clip_model, "backend", img_backend)
    monkeypatch.setattr(document, "backend", doc_backend)
    monkeypatch.setattr(text_model, "backend", doc_backend)

    img_decision = classify_content(img_file, "Images", tree)
    doc_decision = classify_content(doc_file, "Documents", tree)

    movelog.store_embedding(
        str(img_file),
        img_decision.embedding,
        img_decision.model_name,
        img_decision.modality,
        file_hash="img-h",
    )
    movelog.store_embedding(
        str(doc_file),
        doc_decision.embedding,
        doc_decision.model_name,
        doc_decision.modality,
        file_hash="doc-h",
    )

    assert search("desert", k=5) == {
        "images": [SearchResult(path=str(img_file), modality="image", score=pytest.approx(1.0))],
        "documents": [],
    }
    assert search("report", k=5) == {
        "images": [],
        "documents": [SearchResult(path=str(doc_file), modality="document", score=pytest.approx(1.0))],
    }
