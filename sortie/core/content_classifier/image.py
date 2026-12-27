import numpy as np
from collections import OrderedDict
from sortie.core.content_classifier.clip_model import backend, MODEL_ID
from typing import NamedTuple
from sortie.core.content_classifier.candidates import candidates
import logging
logger = logging.getLogger(__name__)

class ImageResult(NamedTuple):
    # Represents the result of classifying an image.
    name: str
    confidence: float
    embedding: np.ndarray
    model_name: str  # Name of the model and its weights


THRESHOLD = 0.22  # Placeholder. Calibrating later
_text_cache = OrderedDict()


def image_candidates(tree):
    """
    Returns [(subcategory_name, [prompt])] for all prompts in the branch.

    Args:
        tree (CategoryNode): The root of the category tree.
    """

    return candidates(tree, "Images")


def _text_features(candidates):
    """
    Converts each subcategory's text prompts into a single noramlized CLIP embedding vector along with caching

    Args:
        candidates (list): List of tuples containing subcategory names and their corresponding prompts.
    Returns:
         (K, 512) array
    """

    key = tuple((name, tuple(prompts)) for name, prompts in candidates)
    if key in _text_cache:
        _text_cache.move_to_end(key)  
        return _text_cache[key]

    flat = [p for _, prompts in candidates for p in prompts]
    f = backend.encode_texts(flat)
    rows, i = [], 0

    for _, prompts in candidates:
        avg = f[i:i+len(prompts)].mean(axis=0)
        rows.append(avg/np.linalg.norm(avg))
        i += len(prompts)

    out = np.stack(rows)
    _text_cache[key] = out
    while len(_text_cache) > THRESHOLD:
        _text_cache.popitem(last=False) 
    return out


def image_features(path, active_backend=None):
    """ Converts an image into a normalized CLIP embedding vector. """
    be = backend if active_backend is None else active_backend
    if not be.ensure_loaded():
        return None
    from PIL import Image
    with Image.open(path) as img:
        return np.asarray(be.encode_image(img), dtype=np.float32)

def score_image(path, candidates):
    """
    Computes the cosine similarity between the image and every candidates subcategory's

    Args:
        path (str): Path to the image file.
        candidates (list): List of tuples containing subcategory names and their corresponding prompts.
    Returns:
        (scores, embedding)
    """
    # Making sure that the model is loaded into memory, return None if not
    if not backend.ensure_loaded():
        return None, None

    try:
        img_f = image_features(path)
        if img_f is None:
            return None, None
    except Exception as e:
        print(f"Error processing image {path}: {e}")
        logger.warning("Error Processing image %s: %s", path, e)
        return None, None

    sims = img_f @ _text_features(candidates).T
    return sims.tolist(), img_f

def classify_image(path, candidates):
    """
    Returns the highest scoring subcategory for the image, if it exceeds the threshold.

    Args:
        path (str): Path to the image file.
        candidates (list): List of tuples containing subcategory names and their corresponding prompts.
    Returns:
        ImageResult or None: A named tuple containing name of the candidate, confidence level and embedding
    """
    scores, img_f = score_image(path, candidates)
    if scores is None:
        return None
    best = max(range(len(scores)), key = scores.__getitem__)
    return ImageResult(name = candidates[best][0], 
                       confidence = float(scores[best]), 
                       embedding = img_f,
                       model_name = getattr(backend, "model_name", MODEL_ID))  # Use the model name from the backend, or fallback to MODEL_ID

def pick_folder(name, confidence, threshold = THRESHOLD):
    # Picks the folder if the confidence is above the threshold, otherwise returns None
    return name if confidence >= threshold else None