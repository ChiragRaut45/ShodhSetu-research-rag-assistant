"""
Captions extracted figures using a local, open-source vision-language
model (BLIP) -- runs entirely offline once downloaded, no API key, no
data leaving your machine. Consistent with the rest of this project's
"everything local" design (same reasoning as running Ollama locally).

Loaded once and reused (singleton pattern), same approach already used
for the embedding model (embedder.py) and reranker (reranker.py) --
loading a model is slow, so we don't want to repeat it per image.
"""

MODEL_NAME = "Salesforce/blip-image-captioning-base"
MAX_CAPTION_TOKENS = 40

_processor = None
_model = None


def _load_model():
    """Loads BLIP once. Downloads the model (~1GB) on first use only."""
    global _processor, _model
    if _model is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _processor = BlipProcessor.from_pretrained(MODEL_NAME)
        _model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
    return _processor, _model


def caption_image(pil_image) -> str:
    """
    pil_image: a PIL.Image object (RGB)
    Returns a short natural-language caption describing the figure.
    """
    processor, model = _load_model()
    inputs = processor(pil_image, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=MAX_CAPTION_TOKENS)
    caption = processor.decode(output[0], skip_special_tokens=True)
    return caption.strip()
