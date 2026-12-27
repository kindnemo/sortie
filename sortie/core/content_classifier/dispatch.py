import logging
from pathlib import Path
from typing import NamedTuple
import numpy as np
from sortie.core.content_classifier.image import (
    image_candidates, classify_image, pick_folder, THRESHOLD
)
from sortie.core.content_classifier.document import (
    document_candidates, classify_document, DOC_THRESHOLD
)
from sortie.core.content_classifier.text_extract import SUPPORTED_EXTENSIONS as DOCUMENT_EXTENSIONS

logger = logging.getLogger(__name__)

class ContentDecision(NamedTuple):
    subfolder: str | None  # None = "no opinion"
    confidence: float | None = None # None = never judged; a number = the model judged
    embedding: np.ndarray | None = None
    model_name: str | None = None  # Name of the model used for classification
    modality : str = "image"  # "image" or "document"

NO_OPINION = ContentDecision(None)
NEEDS_REVIEW = "Needs Review"
IMAGE_EXTENSION = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

def classify_content(path, top_category, tree, threshold=None) -> ContentDecision:
    """
    Bridge between watcher and CLIP to know if CLIP has classified the file or not
    """

    try:
        # Gate 1: top level check
        cat = top_category.lower()
        if cat == "images":
            extensions = IMAGE_EXTENSION
            get_candidates = image_candidates
            classify_fn = classify_image
            default_threshold = THRESHOLD
            modality = "image"
        elif cat == "documents":
            extensions = DOCUMENT_EXTENSIONS
            get_candidates = document_candidates
            classify_fn = classify_document
            default_threshold = DOC_THRESHOLD
            modality = "document"
        else:
            return NO_OPINION

        # Gate 2: checking if the extension is supported since CLIP and MiniLM can't handle all image file types like svg, .gif, .raw
        if Path(path).suffix.lower() not in extensions : return NO_OPINION

        # Gate 3: Checking if TreeNode has image_candidates
        cands = get_candidates(tree)
        if not cands: return NO_OPINION

        # Gate 4: checking if CLIP has classified or not
        result = classify_fn(path, cands)
        if result is None:
            return NO_OPINION

        # Gate 5: Checking if confidence is higher than threshold
        final_threshold = default_threshold if threshold is None else threshold
        folder = pick_folder(result.name, result.confidence, final_threshold)
        if folder is None:
            return ContentDecision(NEEDS_REVIEW, result.confidence, result.embedding, result.model_name, modality)

        return ContentDecision(folder, result.confidence, result.embedding, result.model_name, modality)


    except Exception:
        logger.exception("content classification failed for %s", path)
        return NO_OPINION


def resolve_model_name(model_module)-> str:
    backend = model_module.backend
    return getattr(backend, "model_name", model_module.MODEL_ID)