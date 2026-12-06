"""Knowledge-base metadata and image access.

``metadata.jsonl`` exists twice: the canonical copy on Drive and a working copy
next to the unzipped images on local disk. ``save_metadata`` writes both.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

from evirag.config import Config
from evirag.jsonl import read_jsonl, write_jsonl
from evirag.schemas import ImageRecord


def load_metadata_file(path: str | Path) -> dict[str, ImageRecord]:
    records: dict[str, ImageRecord] = {}
    for raw in read_jsonl(path, skip_partial_last=False):
        rec = ImageRecord.from_dict(raw)
        if rec.image_id in records:
            raise ValueError(f"duplicate image_id in {path}: {rec.image_id}")
        records[rec.image_id] = rec
    return records


def load_metadata(cfg: Config) -> dict[str, ImageRecord]:
    """Read the local working copy if present, else the Drive copy."""
    for path in (cfg.paths.metadata_local_path, cfg.paths.metadata_drive_path):
        if path.exists():
            return load_metadata_file(path)
    raise FileNotFoundError(
        "metadata.jsonl not found; run `python -m evirag.data.prepare` first "
        f"(looked in {cfg.paths.metadata_local_path} and {cfg.paths.metadata_drive_path})"
    )


def save_metadata(cfg: Config, records: dict[str, ImageRecord] | list[ImageRecord]) -> None:
    items = list(records.values()) if isinstance(records, dict) else list(records)
    rows = [r.to_dict() for r in items]
    write_jsonl(cfg.paths.metadata_drive_path, rows)
    if cfg.paths.metadata_local_path != cfg.paths.metadata_drive_path:
        write_jsonl(cfg.paths.metadata_local_path, rows)


def ensure_local_data(cfg: Config) -> Path:
    """Make sure images + metadata are on local disk (new Colab session).

    Unzips the selected-images bundle from Drive when local images are missing,
    and refreshes local metadata from Drive (Drive is the source of truth).
    """
    local = cfg.paths.local_data_dir
    images_dir = local / "images"
    bundle = cfg.paths.images_bundle_path
    drive_meta = cfg.paths.metadata_drive_path
    incomplete = not (images_dir.exists() and any(images_dir.iterdir()))
    if not incomplete and drive_meta.exists():
        # e.g. TextVQA images were added to the bundle after this disk was filled
        incomplete = any(not (local / r.file).exists() for r in load_metadata_file(drive_meta).values())
    if incomplete:
        if not bundle.exists():
            raise FileNotFoundError(f"no local images and no bundle at {bundle}; run prepare first")
        local.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle) as zf:
            _safe_extract_all(zf, local)
    if drive_meta.exists() and drive_meta != cfg.paths.metadata_local_path:
        shutil.copyfile(drive_meta, cfg.paths.metadata_local_path)
    return local


def _safe_extract_all(zf: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"unsafe path in zip: {member.filename}")
    zf.extractall(dest)


class ImageStore:
    """Loads knowledge-base images as RGB PIL images, with a small LRU cache."""

    def __init__(self, root: str | Path, records: dict[str, ImageRecord], cache_size: int = 64):
        self.root = Path(root)
        self.records = records
        self.cache_size = cache_size
        self._cache: dict[str, Any] = {}

    @classmethod
    def from_config(cls, cfg: Config, records: dict[str, ImageRecord] | None = None) -> ImageStore:
        return cls(cfg.paths.local_data_dir, records if records is not None else load_metadata(cfg))

    def path(self, image_id: str) -> Path:
        return self.root / self.records[image_id].file

    def load(self, image_id: str):
        if image_id in self._cache:
            img = self._cache.pop(image_id)
            self._cache[image_id] = img
            return img
        from PIL import Image

        with Image.open(self.path(image_id)) as im:
            img = im.convert("RGB")
        self._cache[image_id] = img
        if len(self._cache) > self.cache_size:
            self._cache.pop(next(iter(self._cache)))
        return img

    def load_many(self, image_ids: list[str]) -> list:
        return [self.load(i) for i in image_ids]
