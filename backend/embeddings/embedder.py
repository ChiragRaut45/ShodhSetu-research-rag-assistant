"""
Wraps a local sentence-transformers model to turn text into embeddings.
Runs fully offline once the model is downloaded the first time.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDING_MODEL_NAME
from sentence_transformers import SentenceTransformer

_model = None


def get_model():
    """Loads the model once and reuses it (loading is slow, so avoid repeating it)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Takes a list of strings, returns a list of embedding vectors."""
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()
