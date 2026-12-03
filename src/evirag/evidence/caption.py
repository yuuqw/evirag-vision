"""BLIP image captioning (offline, once per knowledge-base image).

Usage (Colab):
    python -m evirag.evidence.caption --config configs/default.yaml

Resumable: results are appended per batch to ``<home>/cache/captions_blip.jsonl``
and already captioned images are skipped. At the end the captions are merged
into ``metadata.jsonl``.
"""

from __future__ import annotations

import argparse
import logging

from evirag.config import Config, add_config_arguments, config_from_args
from evirag.jsonl import append_jsonl, load_done_ids, read_jsonl
from evirag.runtime import batched, move_inputs, resolve_device, resolve_dtype

log = logging.getLogger(__name__)

CAPTIONS_CACHE = "captions_blip.jsonl"


class BlipCaptioner:
    def __init__(self, model_id: str, device: str, dtype, max_new_tokens: int = 30, num_beams: int = 3):
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.device, self.dtype = device, dtype
        self.max_new_tokens, self.num_beams = max_new_tokens, num_beams
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()

    @classmethod
    def from_config(cls, cfg: Config) -> BlipCaptioner:
        device = resolve_device(cfg.runtime.device)
        return cls(
            cfg.models.caption,
            device,
            resolve_dtype(cfg.runtime.blip_dtype, device),
            cfg.evidence.caption_max_new_tokens,
            cfg.evidence.caption_num_beams,
        )

    def caption(self, images: list) -> list[str]:
        import torch

        with torch.inference_mode():
            inputs = self.processor(images=images, return_tensors="pt")
            inputs = move_inputs(inputs, self.device, self.dtype)
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return [text.strip() for text in self.processor.batch_decode(out, skip_special_tokens=True)]


def run_captioning(cfg: Config, captioner: BlipCaptioner | None = None, store=None) -> int:
    """Caption every image missing from the cache, then merge into metadata. Returns #new."""
    from evirag.data.store import ImageStore, load_metadata, save_metadata

    records = load_metadata(cfg)
    cache = cfg.paths.cache_dir / CAPTIONS_CACHE
    done = load_done_ids(cache, "image_id")
    todo = [i for i in records if i not in done]
    log.info("captions: %d done, %d to go", len(done), len(todo))

    if todo:
        store = store or ImageStore(cfg.paths.local_data_dir, records)
        captioner = captioner or BlipCaptioner.from_config(cfg)
        try:
            from tqdm.auto import tqdm
        except ImportError:  # pragma: no cover
            tqdm = lambda x, **_: x  # noqa: E731
        batches = list(batched(todo, cfg.runtime.batch_size))
        for ids in tqdm(batches, desc="caption"):
            caps = captioner.caption(store.load_many(ids))
            append_jsonl(cache, [{"image_id": i, "caption": c, "model": cfg.models.caption} for i, c in zip(ids, caps)])

    captions = {row["image_id"]: row["caption"] for row in read_jsonl(cache)} if cache.exists() else {}
    for image_id, rec in records.items():
        if image_id in captions:
            rec.caption = captions[image_id]
    save_metadata(cfg, records)
    return len(todo)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    n = run_captioning(config_from_args(args))
    print(f"captioned {n} new images")


if __name__ == "__main__":
    main()
