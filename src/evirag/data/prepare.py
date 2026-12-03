"""Build the image knowledge base from the downloaded COCO archives.

Usage (Colab):
    python -m evirag.data.prepare --config configs/default.yaml           # build
    python -m evirag.data.prepare --config configs/default.yaml restore   # new session

Steps (each skipped when already done):
  1. read ``captions_val2017.json`` from the annotations zip (no full extraction)
  2. sample ``coco_count`` image IDs with ``random.Random(seed)``
  3. extract only those JPEGs to ``<local_data>/images/coco_<id>.jpg``
  4. write ``metadata.jsonl`` (Drive + local), the eval-only human captions,
     a zip bundle of the selected images on Drive and ``data_stats.json``.

Human COCO captions are written to a separate eval-only file and never to
``metadata.jsonl``, so they cannot leak into the evidence.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from evirag.config import Config, add_config_arguments, config_from_args
from evirag.data.download import archive_name
from evirag.data.store import ensure_local_data, save_metadata
from evirag.jsonl import write_jsonl
from evirag.schemas import ImageRecord

log = logging.getLogger(__name__)

COCO_CAPTIONS_MEMBER = "annotations/captions_val2017.json"
COCO_IMAGES_PREFIX = "val2017/"
COCO_SOURCE = "coco_val2017"
MIN_IMAGES = 1000

REFERENCE_CAPTIONS_FILE = "coco_reference_captions.jsonl"  # eval only
SELECTION_FILE = "selection.json"
STATS_FILE = "data_stats.json"

_REQUIRED_TOP = ("images", "annotations", "licenses")
_REQUIRED_IMAGE = ("id", "file_name", "license", "coco_url", "width", "height")
_REQUIRED_LICENSE = ("id", "name", "url")
_REQUIRED_ANN = ("image_id", "caption")


def coco_image_id(numeric_id: int) -> str:
    return f"coco_{numeric_id:012d}"


def load_coco_captions(annotations_zip: Path) -> dict[str, Any]:
    with zipfile.ZipFile(annotations_zip) as zf:
        with zf.open(COCO_CAPTIONS_MEMBER) as fh:
            data = json.load(fh)
    check_coco_fields(data)
    return data


def check_coco_fields(data: dict[str, Any]) -> None:
    """Fail early with a clear message if the annotation layout is not what we expect."""
    missing = [k for k in _REQUIRED_TOP if k not in data]
    if missing:
        raise KeyError(f"COCO captions JSON is missing top-level keys {missing}")
    for name, rows, required in (
        ("images", data["images"], _REQUIRED_IMAGE),
        ("licenses", data["licenses"], _REQUIRED_LICENSE),
        ("annotations", data["annotations"], _REQUIRED_ANN),
    ):
        if not rows:
            raise ValueError(f"COCO captions JSON has no {name}")
        absent = [k for k in required if k not in rows[0]]
        if absent:
            raise KeyError(f"COCO {name} entries are missing fields {absent}; got {sorted(rows[0])}")


def select_ids(all_ids: list[int], n: int, seed: int) -> list[int]:
    """Deterministic sample, independent of the input order."""
    pool = sorted(set(all_ids))
    if n > len(pool):
        raise ValueError(f"requested {n} images but only {len(pool)} available")
    return sorted(random.Random(seed).sample(pool, n))


def build_coco_records(data: dict[str, Any], selected: list[int]) -> list[ImageRecord]:
    licenses = {lic["id"]: lic for lic in data["licenses"]}
    images = {img["id"]: img for img in data["images"]}
    records = []
    for num in selected:
        img = images[num]
        lic = licenses.get(img["license"])
        license_str = f"{lic['name']} ({lic['url']})" if lic else f"COCO license id {img['license']}"
        image_id = coco_image_id(num)
        records.append(
            ImageRecord(
                image_id=image_id,
                file=f"images/{image_id}.jpg",
                source_dataset=COCO_SOURCE,
                source_url=img["coco_url"],
                license=license_str,
                width=int(img["width"]),
                height=int(img["height"]),
            )
        )
    return records


def reference_captions(data: dict[str, Any], selected: list[int]) -> list[dict[str, Any]]:
    wanted = set(selected)
    by_image: dict[int, list[str]] = {}
    for ann in data["annotations"]:
        if ann["image_id"] in wanted:
            by_image.setdefault(ann["image_id"], []).append(ann["caption"].strip())
    return [{"image_id": coco_image_id(n), "captions": by_image.get(n, [])} for n in selected]


def extract_images(images_zip: Path, data: dict[str, Any], selected: list[int], local_dir: Path) -> int:
    """Extract only the selected JPEGs. Existing non-empty files are skipped."""
    out_dir = local_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    file_names = {img["id"]: img["file_name"] for img in data["images"]}
    written = 0
    with zipfile.ZipFile(images_zip) as zf:
        for num in selected:
            target = out_dir / f"{coco_image_id(num)}.jpg"
            if target.exists() and target.stat().st_size > 0:
                continue
            member = COCO_IMAGES_PREFIX + file_names[num]
            tmp = target.with_suffix(".jpg.tmp")
            with zf.open(member) as src, open(tmp, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            tmp.replace(target)
            written += 1
    return written


def bundle_images(local_dir: Path, records: list[ImageRecord], bundle: Path) -> None:
    """Zip the selected images (stored, JPEGs do not compress) for Drive."""
    bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp = bundle.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        for rec in records:
            zf.write(local_dir / rec.file, arcname=rec.file)
    tmp.replace(bundle)


def compute_stats(records: list[ImageRecord], seed: int) -> dict[str, Any]:
    return {
        "total_images": len(records),
        "meets_minimum_1000": len(records) >= MIN_IMAGES,
        "seed": seed,
        "by_source": dict(Counter(r.source_dataset for r in records)),
        "by_license": dict(Counter(r.license for r in records).most_common()),
    }


def run_prepare(cfg: Config, *, force_bundle: bool = False) -> dict[str, Any]:
    if cfg.data.include_textvqa:
        raise NotImplementedError("TextVQA preparation is part of M7 and not implemented yet")
    downloads = cfg.paths.downloads_dir
    ann_zip = downloads / archive_name(cfg.data.coco_annotations_url)
    img_zip = downloads / archive_name(cfg.data.coco_images_url)
    for path in (ann_zip, img_zip):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m evirag.data.download` first")

    data = load_coco_captions(ann_zip)
    selected = select_ids([img["id"] for img in data["images"]], cfg.data.coco_count, cfg.data.seed)
    records = build_coco_records(data, selected)
    if len(records) < MIN_IMAGES:
        log.warning("only %d images selected (< %d required by the assignment)", len(records), MIN_IMAGES)

    local = cfg.paths.local_data_dir
    written = extract_images(img_zip, data, selected, local)
    log.info("extracted %d new images (%d selected)", written, len(selected))

    # Keep captions/OCR already produced by later stages when re-running prepare.
    existing = cfg.paths.metadata_drive_path
    if existing.exists():
        from evirag.data.store import load_metadata_file

        old = load_metadata_file(existing)
        for rec in records:
            if rec.image_id in old:
                rec.caption = old[rec.image_id].caption
                rec.ocr_text = old[rec.image_id].ocr_text
    save_metadata(cfg, records)

    data_dir = cfg.paths.data_dir
    write_jsonl(data_dir / REFERENCE_CAPTIONS_FILE, reference_captions(data, selected))
    (data_dir / SELECTION_FILE).write_text(
        json.dumps({"seed": cfg.data.seed, "coco_val2017_ids": selected}, indent=1), encoding="utf-8"
    )

    bundle = cfg.paths.images_bundle_path
    if force_bundle or written or not bundle.exists():
        bundle_images(local, records, bundle)

    stats = compute_stats(records, cfg.data.seed)
    results = cfg.paths.results_dir
    results.mkdir(parents=True, exist_ok=True)
    (results / STATS_FILE).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("action", nargs="?", default="build", choices=["build", "restore"])
    parser.add_argument("--force-bundle", action="store_true", help="rebuild the Drive image zip")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config_from_args(args)
    if args.action == "restore":
        print(f"local data ready at {ensure_local_data(cfg)}")
        return
    stats = run_prepare(cfg, force_bundle=args.force_bundle)
    print(json.dumps({k: v for k, v in stats.items() if k != "by_license"}, indent=2))


if __name__ == "__main__":
    main()
