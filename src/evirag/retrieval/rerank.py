"""BLIP image-text matching (ITM) reranker.

Score = softmax over the ITM head logits, column 1 ("match"), so it is a
probability in [0, 1] that Gate 1 can threshold directly.
"""

from __future__ import annotations

from evirag.config import Config
from evirag.runtime import batched, move_inputs, resolve_device, resolve_dtype

ITM_MATCH_COLUMN = 1


class BlipItmReranker:
    def __init__(self, model_id: str, device: str, dtype, batch_size: int = 32):
        from transformers import BlipForImageTextRetrieval, BlipProcessor

        self.device, self.dtype, self.batch_size = device, dtype, batch_size
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForImageTextRetrieval.from_pretrained(model_id, dtype=dtype).to(device).eval()

    @classmethod
    def from_config(cls, cfg: Config) -> BlipItmReranker:
        device = resolve_device(cfg.runtime.device)
        return cls(cfg.models.itm, device, resolve_dtype(cfg.runtime.blip_dtype, device), cfg.runtime.batch_size)

    def score(self, text: str, images: list) -> list[float]:
        """ITM match probability of ``text`` against each image."""
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for chunk in batched(images, self.batch_size):
                inputs = self.processor(
                    images=chunk, text=[text] * len(chunk), return_tensors="pt", padding=True, truncation=True
                )
                out = self.model(**move_inputs(inputs, self.device, self.dtype), use_itm_head=True)
                probs = torch.softmax(out.itm_score.float(), dim=-1)[:, ITM_MATCH_COLUMN]
                scores.extend(probs.cpu().tolist())
        return scores
