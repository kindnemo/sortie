from dataclasses import dataclass
from collections import Counter
import logging
import sqlite3
import numpy as np
from pathlib import Path

from sortie.core import movelog
from sortie.core.content_classifier import clip_model, text_model
from sortie.core.content_classifier.dispatch import resolve_model_name

logger = logging.getLogger(__name__)

def load_embeddings(
        conn: sqlite3.Connection,
        model_name: str,
        expected_dim: int | None = None,
        ) -> tuple[np.ndarray, list[str]]:
    rows = conn.execute(
        "SELECT file_path, embedding FROM embeddings WHERE model_name = ? ORDER BY id", (model_name,),
    )

    decoded : list[tuple[str,np.ndarray]] = []

    for file_path, blob in rows:
        if blob is None or len(blob) == 0 or len(blob) % 4 != 0:
            logger.warning("Skipping malformed (empty or bad length) embedding for %s", file_path)
            continue

        vec = np.frombuffer(blob, dtype = np.float32)
        if not np.isfinite(vec).all():
            logger.warning("Skipping corrupt embedding for %s", file_path)
            continue

        decoded.append((file_path, vec))


    if not decoded:
        dim = 0 if expected_dim is None else expected_dim
        return np.empty((0, dim), dtype=np.float32), []

    target_dim = expected_dim
    if target_dim is None:
        target_dim = Counter(vec.shape[0] for _,  vec in decoded).most_common(1)[0][0]

    paths, vectors = [], []

    for file_path, vec in decoded:
        if vec.shape[0] != target_dim:
            logger.warning(
                "Skipping embedding for %s: expected dim %d, got %d",
                file_path,
                target_dim,
                vec.shape[0],
            )
            continue

        paths.append(file_path)
        vectors.append(vec)

    if not vectors:
        dim = 0 if expected_dim is None else expected_dim
        return np.empty((0,dim), dtype=np.float32), []

    matrix = np.stack(vectors).astype(np.float32, copy = False)
    return matrix, paths


def rank(query_vec, matrix, paths, k) -> list[tuple[str, float]]:
    """Ranks the entire dataset against the query"""
    q = np.asarray(query_vec)
    m = np.asarray(matrix)

    if q.ndim != 1:
        raise ValueError(f"query vector must be 1D, got shape: {q.shape}")
    if m.ndim != 2:
        raise ValueError(f"Matrix must be 2D, got shape {m.shape}")
    if len(paths) != m.shape[0]:
        raise ValueError(f"Paths length ({len(paths)}) does not match matrix rows ({m.shape[0]})")
    if m.shape[0] == 0 or k<= 0:
        return []
    if m.shape[1] != q.shape[0]:
        raise ValueError(f"Matrix dim ({m.shape[1]}) does not match query vector dim ({q.shape[0]})")

    scores = m @ q #dot product of query vector and DB matrix
    top_indices = np.argsort(-scores)[:k]
    return [(paths[int(i)], float(scores[i])) for i in top_indices]



def encode_query(backend, query: str) -> np.ndarray | None:
    "Encodes the search query into a 1D float32 vector"
    if not isinstance(query, str) or not query.strip():
        return None
    if not backend.ensure_loaded():
        return None

    vecs = np.asarray(backend.encode_texts([query]), dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != 1:
        raise ValueError(f"Expected shape (1, dim) from encode_texts, got {vecs.shape}")
    return vecs[0]


@dataclass(frozen=True) #Makes the class immutable
class SearchResult:
    path: str
    modality: str
    score: float

# Calibrated through testing don't change
# (24-12-2026) Query Count : 23, Noise Ceiling : 0.2478 / 0.1693
IMAGE_SEARCH_MIN_SCORE = 0.25 
DOC_SEARCH_MIN_SCORE = 0.20

_MODALITIES_ = (
    ("images", clip_model, "image", IMAGE_SEARCH_MIN_SCORE),
    ("documents", text_model, "document", DOC_SEARCH_MIN_SCORE),
)

def _has_embeddings(conn: sqlite3.Connection, model_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM embeddings WHERE model_name = ? LIMIT 1",
        (model_name,),
    ).fetchone()
    return row is not None

def _search_modality(
        conn: sqlite3.Connection,
        model_module,
        modality: str,
        query: str,
        k: int,
        min_score: float | None = None
) -> list[SearchResult]:
    backend = model_module.backend
    model_name = resolve_model_name(model_module)

    if not _has_embeddings(conn, model_name):
        return []

    query_vec = encode_query(backend, query)
    if query_vec is None:
        return []

    matrix, paths = load_embeddings(conn, model_name, expected_dim = query_vec.shape[0])
    ranked = rank(query_vec, matrix, paths, k = len(paths))

    results : list[SearchResult] = []

    # Iterating over the files and finding out the scores
    for file_path, score in ranked:
        if not Path(file_path).is_file():
            continue
        results.append(SearchResult(path=file_path, modality=modality, score=score))
        # Only showing top K results
        if len(results) >= k:
            break

    if not results or (min_score is not None and results[0].score < min_score):
        return []

    return results


def search(query: str, k: int = 10, conn: sqlite3.Connection | None = None, min_scores: dict[str, float | None] | None = None) -> dict[str, list[SearchResult]]:
    """Searches both images and documents embeddings, grouped by modality"""

    results = {
        group: [] for group, _, _, _ in _MODALITIES_
    }

    if not isinstance(query, str) or not query.strip() or k <= 0:
        return results

    own_conn = conn is None
    active_conn = movelog._connect() if own_conn else conn

    # Trying for each modaliity
    try:
        for group, model_module, modality, default_min in _MODALITIES_:
            cutoff = (
                min_scores[group]
                if(min_scores is not None and group in min_scores)
                else default_min
            )
            try:
                results[group] = _search_modality(active_conn, model_module, modality, query, k, min_score=cutoff)
            except Exception:
                logger.exception("Search failed for %s", group)
                results[group] = []
    finally:
        if own_conn:
            active_conn.close()
    return results