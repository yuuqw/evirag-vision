"""Targeted BLIP VQA: ask the user's question of each retrieved image."""

from __future__ import annotations

import re

from evirag.config import Config
from evirag.runtime import batched, move_inputs, resolve_device, resolve_dtype

_QUESTION_START = re.compile(
    r"^(what|which|who|whom|whose|where|when|why|how|is|are|was|were|do|does|did|can|could|"
    r"will|would|should|has|have|had)\b",
    re.IGNORECASE,
)
GENERIC_VQA_QUESTION = "what is shown in this image?"


def build_vqa_question(user_question: str) -> str:
    """The VQA question asked of every image.

    A real question is used as-is (BLIP-VQA answers short questions well).
    A non-question request such as "show me a red bus" falls back to a
    generic description template.
    """
    q = " ".join(user_question.split())
    if q.endswith("?") or _QUESTION_START.match(q):
        return q if q.endswith("?") else q + "?"
    return GENERIC_VQA_QUESTION


class BlipVqa:
    def __init__(self, model_id: str, device: str, dtype, max_new_tokens: int = 10, batch_size: int = 32):
        from transformers import BlipForQuestionAnswering, BlipProcessor

        self.device, self.dtype = device, dtype
        self.max_new_tokens, self.batch_size = max_new_tokens, batch_size
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForQuestionAnswering.from_pretrained(model_id, dtype=dtype).to(device).eval()

    @classmethod
    def from_config(cls, cfg: Config) -> BlipVqa:
        device = resolve_device(cfg.runtime.device)
        return cls(
            cfg.models.vqa,
            device,
            resolve_dtype(cfg.runtime.blip_dtype, device),
            cfg.evidence.vqa_max_new_tokens,
            cfg.runtime.batch_size,
        )

    def answer(self, images: list, questions: list[str]) -> list[str]:
        import torch

        if len(images) != len(questions):
            raise ValueError("images and questions must have the same length")
        answers: list[str] = []
        with torch.inference_mode():
            for chunk in batched(list(zip(images, questions)), self.batch_size):
                imgs, qs = zip(*chunk)
                inputs = self.processor(images=list(imgs), text=list(qs), return_tensors="pt", padding=True)
                out = self.model.generate(**move_inputs(inputs, self.device, self.dtype), max_new_tokens=self.max_new_tokens)
                answers.extend(t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True))
        return answers
