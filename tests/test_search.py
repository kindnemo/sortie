import logging
import sqlite3

import numpy as np
import pytest

from sortie.core.search import load_embeddings, rank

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
