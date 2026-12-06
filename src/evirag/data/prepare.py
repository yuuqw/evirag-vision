"""Build the image knowledge base from the downloaded COCO archives.

Usage (Colab):
    python -m evirag.data.prepare --config configs/default.yaml           # build
    python -m evirag.data.prepare --config configs/default.yaml restore   # new session

Steps (each skipped when already done):
  1. read ``captions_val2017.json`` from the annotations zip (no full extraction)
  2. sample ``coco_count`` image IDs with ``random.Random(seed)``
  3. extract only those JPEGs to ``<local_data>/images/coco_<id>.jpg``
  4. if ``data.include_textvqa``: sample ``textvqa_count`` TextVQA val images
     (text-heavy scenes for the OCR extension) and read only those JPEGs from
     the 7 GB archive with HTTP Range requests
  5. write ``metadata.jsonl`` (Drive + local), the eval-only human captions /
     object labels / TextVQA questions, a zip bundle of the selected images on
     Drive and ``data_stats.json``.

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
COCO_INSTANCES_MEMBER = "annotations/instances_val2017.json"
INSTANCES_FILE = "coco_instances_selected.jsonl"  # eval only: object labels of the selected images
COCO_IMAGES_PREFIX = "val2017/"
COCO_SOURCE = "coco_val2017"
MIN_IMAGES = 1000

REFERENCE_CAPTIONS_FILE = "coco_reference_captions.jsonl"  # eval only
SELECTION_FILE = "selection.json"
STATS_FILE = "data_stats.json"

TEXTVQA_SOURCE = "textvqa_val"
TEXTVQA_IMAGES_PREFIX = "train_images/"  # val images live in the train_images/ folder of the archive
TEXTVQA_QUESTIONS_FILE = "textvqa_questions_selected.jsonl"  # eval only: questions + 10 human answers
_REQUIRED_TEXTVQA = ("image_id", "question", "question_id", "answers", "image_width", "image_height",
                     "flickr_original_url")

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


def load_coco_instances(annotations_zip: Path) -> dict[str, Any]:
    with zipfile.ZipFile(annotations_zip) as zf:
        with zf.open(COCO_INSTANCES_MEMBER) as fh:
            data = json.load(fh)
    for key, required in (("annotations", ("image_id", "category_id", "area", "bbox", "iscrowd")),
                          ("categories", ("id", "name", "supercategory"))):
        if not data.get(key):
            raise KeyError(f"COCO instances JSON has no {key}")
        absent = [k for k in required if k not in data[key][0]]
        if absent:
            raise KeyError(f"COCO instances {key} entries are missing fields {absent}")
    return data


def instances_for(instances: dict[str, Any], captions: dict[str, Any], selected: list[int]) -> list[dict[str, Any]]:
    """Per selected image: size and its labelled objects (eval-only, never used as evidence)."""
    names = {c["id"]: c["name"] for c in instances["categories"]}
    sizes = {img["id"]: (img["width"], img["height"]) for img in captions["images"]}
    wanted = set(selected)
    objects: dict[int, list[dict[str, Any]]] = {n: [] for n in selected}
    for ann in instances["annotations"]:
        if ann["image_id"] in wanted:
            objects[ann["image_id"]].append(
                {
                    "category": names[ann["category_id"]],
                    "area": round(float(ann["area"]), 1),
                    "bbox": [round(float(v), 1) for v in ann["bbox"]],
                    "iscrowd": int(ann["iscrowd"]),
                }
            )
    return [
        {"image_id": coco_image_id(n), "width": sizes[n][0], "height": sizes[n][1], "objects": objects[n]}
        for n in selected
    ]


def write_eval_annotations(cfg: Config, ann_zip: Path | None = None) -> Path:
    """(Re)write the eval-only object annotations of the selected images to Drive."""
    ann_zip = ann_zip or cfg.paths.downloads_dir / archive_name(cfg.data.coco_annotations_url)
    selection = json.loads((cfg.paths.data_dir / SELECTION_FILE).read_text(encoding="utf-8"))
    rows = instances_for(load_coco_instances(ann_zip), load_coco_captions(ann_zip), selection["coco_val2017_ids"])
    out = cfg.paths.data_dir / INSTANCES_FILE
    write_jsonl(out, rows)
    return out


def _extract_members(zf: zipfile.ZipFile, members: dict[str, str], out_dir: Path) -> int:
    """Copy ``members`` ({target file name: zip member}) to ``out_dir``; skip existing files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, member in members.items():
        target = out_dir / name
        if target.exists() and target.stat().st_size > 0:
            continue
        tmp = target.with_suffix(".jpg.tmp")
        with zf.open(member) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        tmp.replace(target)
        written += 1
    return written


def extract_images(images_zip: Path, data: dict[str, Any], selected: list[int], local_dir: Path) -> int:
    """Extract only the selected JPEGs. Existing non-empty files are skipped."""
    file_names = {img["id"]: img["file_name"] for img in data["images"]}
    members = {f"{coco_image_id(n)}.jpg": COCO_IMAGES_PREFIX + file_names[n] for n in selected}
    with zipfile.ZipFile(images_zip) as zf:
        return _extract_members(zf, members, local_dir / "images")


# --------------------------------------------------------------------------- TextVQA (OCR extension)


def textvqa_image_id(raw_id: str) -> str:
    return f"textvqa_{raw_id}"


def load_textvqa(json_path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rows = data.get("data") if isinstance(data, dict) else None
    if not rows:
        raise KeyError("TextVQA JSON has no 'data' list")
    absent = [k for k in _REQUIRED_TEXTVQA if k not in rows[0]]
    if absent:
        raise KeyError(f"TextVQA entries are missing fields {absent}; got {sorted(rows[0])}")
    return rows


def build_textvqa_records(rows: list[dict[str, Any]], selected: list[str], license_str: str) -> list[ImageRecord]:
    first = {}
    for row in rows:
        first.setdefault(row["image_id"], row)
    records = []
    for raw in selected:
        row = first[raw]
        image_id = textvqa_image_id(raw)
        records.append(
            ImageRecord(
                image_id=image_id,
                file=f"images/{image_id}.jpg",
                source_dataset=TEXTVQA_SOURCE,
                source_url=row["flickr_original_url"] or row.get("flickr_300k_url") or "https://textvqa.org",
                license=license_str,
                width=int(row["image_width"]),
                height=int(row["image_height"]),
            )
        )
    return records


def textvqa_questions_for(rows: list[dict[str, Any]], selected: list[str]) -> list[dict[str, Any]]:
    """Eval-only: every TextVQA question (with its 10 human answers) about a selected image."""
    wanted = set(selected)
    return [
        {"image_id": textvqa_image_id(r["image_id"]), "question_id": r["question_id"],
         "question": r["question"], "answers": list(r["answers"])}
        for r in rows if r["image_id"] in wanted
    ]


def open_textvqa_images(cfg: Config) -> zipfile.ZipFile:
    """Local archive if it was downloaded, else read the remote one with HTTP Range."""
    local = cfg.paths.downloads_dir / archive_name(cfg.data.textvqa_images_url)
    if local.exists():
        return zipfile.ZipFile(local)
    from evirag.data.remote_zip import open_remote_zip

    log.info("reading TextVQA images remotely (HTTP range): %s", cfg.data.textvqa_images_url)
    return open_remote_zip(cfg.data.textvqa_images_url)


def prepare_textvqa(cfg: Config) -> tuple[list[ImageRecord], list[str], int]:
    """Select ``textvqa_count`` val images, extract them, write the eval-only questions."""
    json_path = cfg.paths.downloads_dir / archive_name(cfg.data.textvqa_json_url)
    if not json_path.exists():
        raise FileNotFoundError(f"{json_path} not found; run `python -m evirag.data.download` first")
    rows = load_textvqa(json_path)
    selected = sorted(random.Random(cfg.data.seed).sample(sorted({r["image_id"] for r in rows}),
                                                          cfg.data.textvqa_count))
    records = build_textvqa_records(rows, selected, cfg.data.textvqa_license)
    out_dir = cfg.paths.local_data_dir / "images"
    members = {f"{textvqa_image_id(raw)}.jpg": f"{TEXTVQA_IMAGES_PREFIX}{raw}.jpg" for raw in selected}
    missing = {k: v for k, v in members.items() if not ((out_dir / k).exists() and (out_dir / k).stat().st_size)}
    written = 0
    if missing:
        with open_textvqa_images(cfg) as zf:
            written = _extract_members(zf, missing, out_dir)
    write_jsonl(cfg.paths.data_dir / TEXTVQA_QUESTIONS_FILE, textvqa_questions_for(rows, selected))
    return records, selected, written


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
    downloads = cfg.paths.downloads_dir
    ann_zip = downloads / archive_name(cfg.data.coco_annotations_url)
    img_zip = downloads / archive_name(cfg.data.coco_images_url)
    for path in (ann_zip, img_zip):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m evirag.data.download` first")

    data = load_coco_captions(ann_zip)
    selected = select_ids([img["id"] for img in data["images"]], cfg.data.coco_count, cfg.data.seed)
    records = build_coco_records(data, selected)

    local = cfg.paths.local_data_dir
    written = extract_images(img_zip, data, selected, local)
    log.info("extracted %d new COCO images (%d selected)", written, len(selected))
    selection: dict[str, Any] = {"seed": cfg.data.seed, "coco_val2017_ids": selected}
    if cfg.data.include_textvqa:
        tv_records, tv_selected, tv_written = prepare_textvqa(cfg)
        log.info("extracted %d new TextVQA images (%d selected)", tv_written, len(tv_selected))
        records += tv_records
        written += tv_written
        selection["textvqa_val_ids"] = tv_selected
    if len(records) < MIN_IMAGES:
        log.warning("only %d images selected (< %d required by the assignment)", len(records), MIN_IMAGES)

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
    (data_dir / SELECTION_FILE).write_text(json.dumps(selection, indent=1), encoding="utf-8")
    write_jsonl(data_dir / INSTANCES_FILE, instances_for(load_coco_instances(ann_zip), data, selected))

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
