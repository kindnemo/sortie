import logging
import numpy as np
import threading

logger = logging.getLogger(__name__)

_model = None
_load_failed = False

MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
MODEL_ID = MODEL_NAME

_load_lock = threading.Lock()

def load_text_model() -> bool:
    """
    Returns True if the model is ready, False if we should abstain.
    """
    global _model, _load_failed
    if _model is not None:
        return True
    if _load_failed:
        return False

    with _load_lock:
        if _model is not None:
            return True
        if _load_failed:
            return False 

        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(MODEL_NAME)
            return True

        except Exception:
            logger.exception("Failed to load text classification mo`del: %s", MODEL_NAME)
            _load_failed = True
            return False


class TextBackend:
    model_name = MODEL_ID

    def is_loaded(self) -> bool:
        return _model is not None

    def ensure_loaded(self) -> bool:
        return load_text_model()

    def _require_loaded(self):
        if not self.ensure_loaded():
            raise RuntimeError("Text model is not loaded. call ensure_loaded()")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self._require_loaded()

        return _model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

backend = TextBackend()

        

