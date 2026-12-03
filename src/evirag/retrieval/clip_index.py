"""CLIP embeddings + FAISS ``IndexFlatIP`` over L2-normalised vectors.

Usage (Colab):
    python -m evirag.retrieval.clip_index build --config configs/default.yaml
    python -m evirag.retrieval.clip_index query --config configs/default.yaml --text "a dog on a skateboard"

Files written to ``<home>/index``:
    clip.faiss          the index (row i <-> image_ids[i])
    image_ids.json      image IDs in index order
    clip_embeds.npy     the raw normalised image embeddings
    index_meta.json     model id, dim, count
Embeddings are cached per batch in ``<home>/cache/clip_embeds_partial.npz`` so an
interrupted build resumes.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from evirag.config import Config, add_config_arguments, config_from_args
from evirag.runtime import batched, move_inputs, resolve_device

log = logging.getLogger(__name__)

INDEX_FILE = "clip.faiss"
IDS_FILE = "image_ids.json"
EMBEDS_FILE = "clip_embeds.npy"
META_FILE = "index_meta.json"
PARTIAL_FILE = "clip_embeds_partial.npz"


def l2_normalize(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def _as_embedding_tensor(output):
    """``get_*_features`` returns a tensor in older Transformers and an output
    object (with the projected embeddings in ``pooler_output``) in newer ones."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for name in ("pooler_output", "image_embeds", "text_embeds"):
        value = getattr(output, name, None)
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"cannot find embeddings in {type(output).__name__}")


class ClipEncoder:
    """CLIP image/text encoder returning L2-normalised float32 numpy arrays."""

    def __init__(self, model_id: str, device: str):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        # fp32: the model is small and retrieval scores stay comparable across runs.
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()

    @classmethod
    def from_config(cls, cfg: Config) -> ClipEncoder:
        return cls(cfg.models.clip, resolve_device(cfg.runtime.device))

    def encode_images(self, images: list):
        import torch

        with torch.inference_mode():
            inputs = move_inputs(self.processor(images=images, return_tensors="pt"), self.device)
            feats = _as_embedding_tensor(self.model.get_image_features(**inputs))
        return l2_normalize(feats.float().cpu().numpy())

    def encode_texts(self, texts: list[str]):
        import torch

        with torch.inference_mode():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
            feats = _as_embedding_tensor(self.model.get_text_features(**move_inputs(inputs, self.device)))
        return l2_normalize(feats.float().cpu().numpy())


class ClipIndex:
    """FAISS inner-product index with the image IDs in index order."""

    def __init__(self, index, image_ids: list[str]):
        if index.ntotal != len(image_ids):
            raise ValueError(f"index has {index.ntotal} vectors but {len(image_ids)} ids")
        self.index = index
        self.image_ids = image_ids

    @classmethod
    def from_embeddings(cls, embeddings, image_ids: list[str]) -> ClipIndex:
        import faiss

        emb = l2_normalize(embeddings)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(index, list(image_ids))

    @classmethod
    def load(cls, index_dir: str | Path) -> ClipIndex:
        import faiss

        index_dir = Path(index_dir)
        index = faiss.read_index(str(index_dir / INDEX_FILE))
        ids = json.loads((index_dir / IDS_FILE).read_text(encoding="utf-8"))
        return cls(index, ids)

    def save(self, index_dir: str | Path, meta: dict | None = None) -> None:
        import faiss

        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / INDEX_FILE))
        (index_dir / IDS_FILE).write_text(json.dumps(self.image_ids), encoding="utf-8")
        if meta is not None:
            (index_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def search(self, query_vectors, k: int) -> list[list[tuple[str, float]]]:
        k = min(k, len(self.image_ids))
        scores, idx = self.index.search(l2_normalize(query_vectors), k)
        return [
            [(self.image_ids[j], float(s)) for j, s in zip(row_idx, row_scores) if j >= 0]
            for row_idx, row_scores in zip(idx, scores)
        ]


class ClipRetriever:
    """Text -> top-k image IDs with cosine similarity."""

    def __init__(self, encoder: ClipEncoder, index: ClipIndex):
        self.encoder, self.index = encoder, index

    @classmethod
    def from_config(cls, cfg: Config, encoder: ClipEncoder | None = None) -> ClipRetriever:
        return cls(encoder or ClipEncoder.from_config(cfg), ClipIndex.load(cfg.paths.index_dir))

    def search(self, text: str, k: int) -> list[tuple[str, float]]:
        return self.index.search(self.encoder.encode_texts([text]), k)[0]


def build_index(cfg: Config, encoder: ClipEncoder | None = None, store=None, force: bool = False) -> ClipIndex:
    import numpy as np

    from evirag.data.store import ImageStore, load_metadata

    records = load_metadata(cfg)
    image_ids = list(records)
    index_dir = cfg.paths.index_dir
    if not force and (index_dir / IDS_FILE).exists():
        if json.loads((index_dir / IDS_FILE).read_text(encoding="utf-8")) == image_ids:
            log.info("index already up to date (%d images)", len(image_ids))
            return ClipIndex.load(index_dir)

    partial = cfg.paths.cache_dir / PARTIAL_FILE
    done: dict[str, np.ndarray] = {}
    if partial.exists() and not force:
        with np.load(partial) as z:
            done = dict(zip(z["ids"].tolist(), z["embeds"]))
    todo = [i for i in image_ids if i not in done]
    log.info("clip embeddings: %d cached, %d to go", len(done), len(todo))

    if todo:
        store = store or ImageStore(cfg.paths.local_data_dir, records)
        encoder = encoder or ClipEncoder.from_config(cfg)
        partial.parent.mkdir(parents=True, exist_ok=True)
        for ids in batched(todo, cfg.runtime.batch_size):
            for i, vec in zip(ids, encoder.encode_images(store.load_many(ids))):
                done[i] = vec
            tmp = partial.with_name(partial.stem + ".tmp.npz")
            np.savez(tmp, ids=np.array(list(done)), embeds=np.stack(list(done.values())))
            tmp.replace(partial)

    embeds = np.stack([done[i] for i in image_ids]).astype(np.float32)
    index = ClipIndex.from_embeddings(embeds, image_ids)
    meta = {"model": cfg.models.clip, "dim": int(embeds.shape[1]), "count": len(image_ids), "metric": "inner_product_l2norm"}
    index.save(index_dir, meta)
    np.save(index_dir / EMBEDS_FILE, l2_normalize(embeds))
    return index


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("action", choices=["build", "query"])
    parser.add_argument("--text", help="query text for `query`")
    parser.add_argument("--k", type=int, default=None, help="top-k (default: retrieval.faiss_top_k)")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config_from_args(args)
    if args.action == "build":
        index = build_index(cfg, force=args.force)
        print(f"index: {index.index.ntotal} vectors in {cfg.paths.index_dir}")
        return
    if not args.text:
        parser.error("query needs --text")
    retriever = ClipRetriever.from_config(cfg)
    for rank, (image_id, score) in enumerate(retriever.search(args.text, args.k or cfg.retrieval.faiss_top_k), 1):
        print(f"{rank:>2}  {score:.4f}  {image_id}")


if __name__ == "__main__":
    main()
