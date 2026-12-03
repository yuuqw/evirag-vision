"""FLAN-T5 answer generator (seq2seq, called directly: no ``pipeline()``)."""

from __future__ import annotations

from evirag.config import Config
from evirag.runtime import resolve_device, resolve_dtype


class FlanT5Generator:
    def __init__(self, model_id: str, device: str, dtype, max_input_tokens: int = 512,
                 max_new_tokens: int = 64, num_beams: int = 4):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = device
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens, self.num_beams = max_new_tokens, num_beams
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    @classmethod
    def from_config(cls, cfg: Config) -> FlanT5Generator:
        device = resolve_device(cfg.runtime.device)
        g = cfg.generation
        return cls(cfg.models.generator, device, resolve_dtype(cfg.runtime.generator_dtype, device),
                   g.max_context_tokens, g.max_new_tokens, g.num_beams)

    def count_tokens(self, text: str) -> int:
        """Exact number of encoder tokens, including the end-of-sequence token."""
        return len(self.tokenizer(text).input_ids)

    def generate(self, prompt: str) -> str:
        import torch

        with torch.inference_mode():
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
