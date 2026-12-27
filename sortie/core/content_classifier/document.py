import numpy as np
from collections import OrderedDict
from sortie.core.content_classifier.text_model import backend, MODEL_ID
from typing import NamedTuple
from sortie.core.content_classifier.text_extract import extract_text
from sortie.core.content_classifier.candidates import candidates
import logging
logger = logging.getLogger(__name__)

class DocumentResult(NamedTuple):
    # Represents the result of classifying a Document.
    name: str
    confidence: float
    embedding: np.ndarray
    model_name: str  # Name of the model and its weights


DOC_THRESHOLD = 0.28  # Calibrated score under content-like prompts for OOD documents (e.g., scanned PDFs, empty docs, unsupported formats)
MAX_CACHE_ENTRIES = 8
_text_cache = OrderedDict()


def document_candidates(tree):
    """
    Returns [(subcategory_name, [prompt])] for all prompts in the branch.

    Args:
        tree (CategoryNode): The root of the category tree.
    """

    return candidates(tree, "Documents")


def _text_features(cands):
    """
    Converts each subcategory's text prompts into a single noramlized text model embedding vector along with caching

    Args:
        candidates (list): List of tuples containing subcategory names and their corresponding prompts.
    Returns:
         (K, 384) array
    """

    key = tuple((name, tuple(prompts)) for name, prompts in cands)
    if key in _text_cache:
        _text_cache.move_to_end(key)  
        return _text_cache[key]

    flat = [p for _, prompts in cands for p in prompts]
    f = backend.encode_texts(flat)
    rows, i = [], 0

    for _, prompts in cands:
        avg = f[i:i+len(prompts)].mean(axis=0)
        rows.append(avg/np.linalg.norm(avg))
        i += len(prompts)

    out = np.stack(rows)
    _text_cache[key] = out
    while len(_text_cache) > MAX_CACHE_ENTRIES:
        _text_cache.popitem(last=False) 
    return out


def document_features(path, active_backend=None):
    """Extract a document's text and return its normalized embedding."""
    doc_text = extract_text(path)

    if doc_text is None:
        return None
    be = backend if active_backend is None else active_backend
    if not be.ensure_loaded():
        return None
    return np.asarray(be.encode_texts([doc_text])[0], dtype=np.float32)


def score_document(path, cands):
    """Return similarity scores and the document embedding, if available."""

    if not cands:
        return None, None

    try:
        doc_f = document_features(path)
    except Exception as e:
        logger.warning("Error processing document %s: %s", path, e)
        return None, None

    # Includes unsupported files, scanned PDFs, empty documents, etc.
    if doc_f is None:
        return None, None

    sims = doc_f @ _text_features(cands).T
    return sims.tolist(), doc_f


def classify_document(path, cands):
    """Return the best document category and its confidence."""
    scores, doc_f = score_document(path, cands)

    if scores is None:
        return None

    best = max(range(len(scores)), key=scores.__getitem__)
    return DocumentResult(
        name=cands[best][0],
        confidence=float(scores[best]),
        embedding=doc_f,
        model_name=getattr(backend, "model_name", MODEL_ID),
    )

