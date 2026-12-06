"""Cross-encoder reranker over each candidate's TEXT evidence (bonus).

BLIP-ITM judges the question against the pixels. This second opinion judges
the question against what the knowledge base says about the image in words:
its BLIP caption and, when enabled, its OCR text. It helps when the question
names text written in the image ("the sign that says ...") or details the
caption captured. Score = sigmoid of the single relevance logit of
``cross-encoder/ms-marco-MiniLM-L-6-v2``, in [0, 1].

The model is called directly through ``AutoModelForSequenceClassification``
(not a ``pipeline()``) so the activation is explicit and version-independent.
"""

from __future__ import annotations

from evirag.config import Config
from evirag.evidence.text import sanitize
from evirag.runtime import batched, resolve_device
from evirag.schemas import ImageRecord

MAX_LENGTH = 256


def candidate_text(rec: ImageRecord, use_ocr: bool = True) -> str:
    """What the knowledge base says about one image, as a passage for the cross-encoder."""
    parts = [sanitize(rec.caption) or "an image"]
    if use_ocr and rec.ocr_text:
        parts.append(f"Text in the image: {sanitize(rec.ocr_text, 200)}")
    return ". ".join(parts)


def combine(itm: float, text: float, weight: float) -> float:
    """Rank score in [0, 1]: (1 - w) * ITM + w * text."""
    return (1.0 - weight) * itm + weight * text


class CrossEncoderTextReranker:
    def __init__(self, model_id: str, device: str, batch_size: int = 32):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.batch_size = device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
        if self.model.config.num_labels != 1:
            raise ValueError(f"{model_id}: expected a single relevance logit, got {self.model.config.num_labels}")

    @classmethod
    def from_config(cls, cfg: Config) -> CrossEncoderTextReranker:
        return cls(cfg.models.text_reranker, resolve_device(cfg.runtime.device), cfg.runtime.batch_size)

    def score(self, query: str, passages: list[str]) -> list[float]:
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for chunk in batched(passages, self.batch_size):
                inputs = self.tokenizer([query] * len(chunk), list(chunk), padding=True, truncation=True,
                                        max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                logits = self.model(**inputs).logits[:, 0].float()
                scores.extend(torch.sigmoid(logits).cpu().tolist())
        return scores
