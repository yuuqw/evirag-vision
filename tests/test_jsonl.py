import pytest

from evirag.jsonl import append_jsonl, load_done_ids, read_jsonl, write_jsonl


def test_write_and_read_roundtrip_unicode(tmp_path):
    path = tmp_path / "sub" / "x.jsonl"
    recs = [{"id": "a", "text": "chữ tiếng Việt"}, {"id": "b", "n": 2}]
    assert write_jsonl(path, recs) == 2
    assert list(read_jsonl(path)) == recs
    assert not path.with_suffix(".jsonl.tmp").exists()


def test_append_and_resume(tmp_path):
    path = tmp_path / "captions.jsonl"
    assert load_done_ids(path, "image_id") == set()
    append_jsonl(path, [{"image_id": "coco_1"}, {"image_id": "coco_2"}])
    append_jsonl(path, [{"image_id": "coco_3"}])
    assert load_done_ids(path, "image_id") == {"coco_1", "coco_2", "coco_3"}


def test_partial_last_line_skipped_then_repaired(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"image_id": "coco_1"}\n{"image_id": "co', encoding="utf-8")
    assert load_done_ids(path, "image_id") == {"coco_1"}

    append_jsonl(path, [{"image_id": "coco_2"}])
    assert [r["image_id"] for r in read_jsonl(path)] == ["coco_1", "coco_2"]


def test_partial_only_line_is_dropped(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"image_id": "co', encoding="utf-8")
    append_jsonl(path, [{"image_id": "coco_9"}])
    assert [r["image_id"] for r in read_jsonl(path)] == ["coco_9"]


def test_corrupt_middle_line_raises(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\nnot json\n{"a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        list(read_jsonl(path))
