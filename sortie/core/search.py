from collections import Counter
import logging
import sqlite3
import numpy as np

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
            logger.warning("Skipping non-finite embedding for %s", file_path)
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