"""NLI cross-encoder used by Gate 2 (contradiction) and Gate 3 (entailment)."""

from __future__ import annotations

from evirag.config import Config
from evirag.runtime import resolve_device

LABELS = ("contradiction", "entailment", "neutral")


class NliScorer:
    """Wraps a sentence-transformers ``CrossEncoder`` NLI model.

    ``predict`` returns, for each (premise, hypothesis) pair, a dict with the
    probabilities of ``contradiction``, ``entailment`` and ``neutral``. The label
    order is read from the model config, not hard-coded.
    """

    def __init__(self, model_id: str, device: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id, device=device)
        config = getattr(self.model, "config", None) or self.model.model.config
        id2label = {int(k): v.lower() for k, v in config.id2label.items()}
        if sorted(id2label.values()) != sorted(LABELS):
            raise ValueError(f"{model_id}: unexpected NLI labels {id2label}")
        self.labels = [id2label[i] for i in range(len(id2label))]

    @classmethod
    def from_config(cls, cfg: Config) -> NliScorer:
        return cls(cfg.models.nli, resolve_device(cfg.runtime.device))

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        probs = self.model.predict(list(pairs), apply_softmax=True, convert_to_numpy=True, show_progress_bar=False)
        return [{label: float(p) for label, p in zip(self.labels, row)} for row in probs]
