import json
import zipfile

import pytest

from evirag.config import load_config
from evirag.data.prepare import (
    REFERENCE_CAPTIONS_FILE,
    check_coco_fields,
    coco_image_id,
    run_prepare,
    select_ids,
)
from evirag.data.store import ensure_local_data, load_metadata
from evirag.jsonl import read_jsonl

N_IMAGES = 30


def fake_coco(tmp_path):
    """Tiny archives with the real COCO layout (JPEG bytes are fake)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    data = {
        "info": {},
        "licenses": [
            {"id": 1, "name": "Attribution-NonCommercial License", "url": "http://creativecommons.org/licenses/by-nc/2.0/"},
            {"id": 4, "name": "Attribution License", "url": "http://creativecommons.org/licenses/by/2.0/"},
        ],
        "images": [
            {"id": 100 + k, "file_name": f"{100 + k:012d}.jpg", "license": 1 if k % 2 else 4,
             "coco_url": f"http://images.cocodataset.org/val2017/{100 + k:012d}.jpg",
             "flickr_url": "http://farm.example/x.jpg", "width": 640, "height": 480, "date_captured": ""}
            for k in range(N_IMAGES)
        ],
        "annotations": [
            {"image_id": 100 + k, "id": k, "caption": f"human caption {k}"} for k in range(N_IMAGES)
        ],
    }
    with zipfile.ZipFile(raw / "annotations_trainval2017.zip", "w") as zf:
        zf.writestr("annotations/captions_val2017.json", json.dumps(data))
    with zipfile.ZipFile(raw / "val2017.zip", "w") as zf:
        for img in data["images"]:
            zf.writestr(f"val2017/{img['file_name']}", b"\xff\xd8fake-jpeg")
    return data


def cfg_for(tmp_path, n=10):
    return load_config(
        env={"EVIRAG_HOME": str(tmp_path / "drive"), "EVIRAG_LOCAL_DATA": str(tmp_path / "local")},
        overrides={"data.coco_count": n, "paths.downloads": str(tmp_path / "raw")},
    )


def test_select_ids_deterministic_and_order_independent():
    ids = list(range(1000))
    a = select_ids(ids, 50, 42)
    assert a == select_ids(list(reversed(ids)), 50, 42)
    assert a != select_ids(ids, 50, 43)
    assert a == sorted(a) and len(set(a)) == 50
    with pytest.raises(ValueError):
        select_ids(ids, 2000, 42)


def test_check_coco_fields_reports_missing():
    with pytest.raises(KeyError, match="licenses"):
        check_coco_fields({"images": [], "annotations": []})
    bad = {"images": [{"id": 1}], "annotations": [{"image_id": 1, "caption": "x"}],
           "licenses": [{"id": 1, "name": "n", "url": "u"}]}
    with pytest.raises(KeyError, match="file_name"):
        check_coco_fields(bad)


def test_prepare_end_to_end_and_restore(tmp_path):
    fake_coco(tmp_path)
    cfg = cfg_for(tmp_path)
    stats = run_prepare(cfg)
    assert stats["total_images"] == 10
    assert sum(stats["by_license"].values()) == 10

    records = load_metadata(cfg)
    assert len(records) == 10
    rec = next(iter(records.values()))
    assert rec.source_dataset == "coco_val2017"
    assert rec.caption == ""  # human captions never go into metadata
    assert "creativecommons.org" in rec.license
    assert (cfg.paths.local_data_dir / rec.file).read_bytes().startswith(b"\xff\xd8")
    assert cfg.paths.metadata_drive_path.exists() and cfg.paths.metadata_local_path.exists()

    refs = list(read_jsonl(cfg.paths.data_dir / REFERENCE_CAPTIONS_FILE))
    assert len(refs) == 10 and refs[0]["captions"][0].startswith("human caption")
    assert (cfg.paths.results_dir / "data_stats.json").exists()

    # bundle contains exactly the selected images, at the paths metadata points to
    with zipfile.ZipFile(cfg.paths.images_bundle_path) as zf:
        assert sorted(zf.namelist()) == sorted(r.file for r in records.values())

    # rerun is idempotent and keeps captions produced later
    rec.caption = "a generated caption"
    from evirag.data.store import save_metadata

    save_metadata(cfg, records)
    run_prepare(cfg)
    assert load_metadata(cfg)[rec.image_id].caption == "a generated caption"

    # simulate a fresh Colab session: local disk wiped
    import shutil

    shutil.rmtree(cfg.paths.local_data_dir)
    ensure_local_data(cfg)
    assert (cfg.paths.local_data_dir / rec.file).exists()
    assert cfg.paths.metadata_local_path.exists()


def test_coco_image_id_format():
    assert coco_image_id(139) == "coco_000000000139"


def test_prepare_requires_downloads(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        run_prepare(cfg_for(tmp_path))


def test_clip_index_roundtrip(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    from evirag.retrieval.clip_index import ClipIndex

    rng = np.random.default_rng(0)
    emb = rng.normal(size=(6, 8)).astype("float32")
    ids = [f"coco_{k:012d}" for k in range(6)]
    index = ClipIndex.from_embeddings(emb, ids)
    index.save(tmp_path)
    loaded = ClipIndex.load(tmp_path)
    hits = loaded.search(emb[3:4] * 5.0, k=3)[0]  # scale must not matter (L2 norm)
    assert hits[0][0] == ids[3]
    assert abs(hits[0][1] - 1.0) < 1e-5
    assert len(loaded.search(emb[:1], k=50)[0]) == 6
