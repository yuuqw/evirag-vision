"""OCR (EasyOCR) over every knowledge-base image, offline, once.

Usage (Colab):
    python -m evirag.evidence.ocr --config configs/default.yaml

Resumable like captioning: one row per image is appended to
``<home>/cache/ocr_easyocr.jsonl`` and merged into ``metadata.jsonl``
(``ocr_text``). The text is stored as plain data: it is sanitised and quoted
when it reaches a prompt and is never interpreted as an instruction.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from evirag.config import Config, add_config_arguments, config_from_args
from evirag.jsonl import append_jsonl, load_done_ids, read_jsonl

log = logging.getLogger(__name__)

OCR_CACHE = "ocr_easyocr.jsonl"
MAX_OCR_CHARS = 300
FLUSH_EVERY = 16


def join_boxes(results: list[tuple[Any, str, float]], min_confidence: float, max_chars: int = MAX_OCR_CHARS) -> str:
    """EasyOCR ``(bbox, text, confidence)`` boxes -> one line in reading order.

    Boxes below ``min_confidence`` are dropped; the rest are sorted top-to-bottom
    (by the box's top edge, in rows of ~half a box height) then left-to-right.
    """
    kept = []
    for bbox, text, conf in results:
        text = " ".join(str(text).split())
        if not text or conf < min_confidence:
            continue
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        kept.append((min(ys), max(ys) - min(ys), min(xs), text))
    if not kept:
        return ""
    row_h = max(1.0, sorted(h for _, h, _, _ in kept)[len(kept) // 2] / 2)
    kept.sort(key=lambda b: (round(b[0] / row_h), b[2]))
    out = " ".join(t for _, _, _, t in kept)
    return out if len(out) <= max_chars else out[: max_chars - 3].rstrip() + "..."


class EasyOcrReader:
    def __init__(self, languages: list[str], gpu: bool, model_dir: str | None = None):
        import easyocr

        self.reader = easyocr.Reader(list(languages), gpu=gpu, model_storage_directory=model_dir, verbose=False)

    @classmethod
    def from_config(cls, cfg: Config) -> EasyOcrReader:
        from evirag.runtime import resolve_device

        model_dir = cfg.paths.cache_dir / "easyocr_models"  # on Drive: downloaded once
        model_dir.mkdir(parents=True, exist_ok=True)
        return cls(cfg.models.ocr_languages, resolve_device(cfg.runtime.device) == "cuda", str(model_dir))

    def read(self, image) -> list[tuple[Any, str, float]]:
        import numpy as np

        return self.reader.readtext(np.asarray(image), detail=1)


def run_ocr(cfg: Config, reader=None, store=None) -> int:
    """OCR every image missing from the cache, then merge into metadata. Returns #new."""
    from evirag.data.store import ImageStore, load_metadata, save_metadata

    records = load_metadata(cfg)
    cache = cfg.paths.cache_dir / OCR_CACHE
    done = load_done_ids(cache, "image_id")
    todo = [i for i in records if i not in done]
    log.info("ocr: %d done, %d to go", len(done), len(todo))

    if todo:
        store = store or ImageStore(cfg.paths.local_data_dir, records, cache_size=2)
        reader = reader or EasyOcrReader.from_config(cfg)
        try:
            from tqdm.auto import tqdm
        except ImportError:  # pragma: no cover
            tqdm = lambda x, **_: x  # noqa: E731
        buffer = []
        for image_id in tqdm(todo, desc="ocr"):
            boxes = reader.read(store.load(image_id))
            text = join_boxes(boxes, cfg.evidence.ocr_min_confidence)
            buffer.append({"image_id": image_id, "ocr_text": text, "n_boxes": len(boxes), "engine": "easyocr"})
            if len(buffer) >= FLUSH_EVERY:
                append_jsonl(cache, buffer)
                buffer = []
        if buffer:
            append_jsonl(cache, buffer)

    texts = {row["image_id"]: row["ocr_text"] for row in read_jsonl(cache)} if cache.exists() else {}
    for image_id, rec in records.items():
        if image_id in texts:
            rec.ocr_text = texts[image_id]
    save_metadata(cfg, records)
    return len(todo)


def ocr_stats(cfg: Config) -> dict[str, Any]:
    """How many images got any OCR text, per source (written to results/ocr_stats.json)."""
    import json

    from evirag.data.store import load_metadata

    by_source: dict[str, dict[str, int]] = {}
    for rec in load_metadata(cfg).values():
        s = by_source.setdefault(rec.source_dataset, {"images": 0, "with_text": 0})
        s["images"] += 1
        s["with_text"] += bool(rec.ocr_text)
    stats = {"engine": "easyocr", "languages": cfg.models.ocr_languages,
             "min_confidence": cfg.evidence.ocr_min_confidence, "by_source": by_source}
    out = cfg.paths.results_dir / "ocr_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config_from_args(args)
    print(f"OCR on {run_ocr(cfg)} new images")
    print(ocr_stats(cfg))


if __name__ == "__main__":
    main()
