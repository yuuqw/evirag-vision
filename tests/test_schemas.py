import json

import pytest

from evirag.schemas import (
    EvalQuestion,
    Evidence,
    ImageRecord,
    RAGResult,
    SchemaError,
    extract_citations,
    make_cite_id,
)


def _ev(i: int, image_id: str = "coco_000000000139", itm: float = 0.9) -> Evidence:
    return Evidence(
        cite_id=make_cite_id(i),
        image_id=image_id,
        clip_score=0.31,
        itm_score=itm,
        caption="a living room with a television",
        vqa_question="what is on the wall?",
        vqa_answer="clock",
        ocr_text="",
        source_url="http://images.cocodataset.org/val2017/000000000139.jpg",
    )


def _answered(**kw) -> RAGResult:
    base = dict(
        status="answered",
        answer="There is a clock on the wall [IMG-01].",
        citations=["IMG-01"],
        evidence=[_ev(1), _ev(2, "coco_000000000285")],
        abstain_reason=None,
        latency_ms={"retrieval": 12.0, "generation": 300.5},
        citation_method="model",
    )
    base.update(kw)
    return RAGResult(**base)


# ------------------------------------------------------------------ cite ids


def test_make_cite_id():
    assert make_cite_id(1) == "IMG-01"
    assert make_cite_id(12) == "IMG-12"
    assert make_cite_id(100) == "IMG-100"
    with pytest.raises(SchemaError):
        make_cite_id(0)


def test_extract_citations_order_and_dedup():
    text = "A [IMG-02] and B [IMG-01], again [IMG-02]. Not a cite: IMG-03, [img-04]."
    assert extract_citations(text) == ["IMG-02", "IMG-01"]


# ------------------------------------------------------------------ Evidence


def test_evidence_bad_cite_id():
    with pytest.raises(SchemaError, match="cite_id"):
        Evidence("IMG-1", "coco_1", 0.2, 0.5, "", "", "", "", "u")


def test_evidence_itm_must_be_probability():
    with pytest.raises(SchemaError, match="itm_score"):
        _ev(1, itm=3.2)


# ------------------------------------------------------------------ RAGResult


def test_answered_result_valid_and_cited_images():
    res = _answered()
    assert res.cited_image_ids == ["coco_000000000139"]
    assert res.mode == "full_rag"


def test_citation_must_be_in_evidence():
    with pytest.raises(SchemaError, match="not backed"):
        _answered(citations=["IMG-03"])


def test_duplicate_evidence_cite_ids_rejected():
    with pytest.raises(SchemaError, match="duplicate cite_ids"):
        _answered(evidence=[_ev(1), _ev(1)])


def test_answered_must_not_have_reason():
    with pytest.raises(SchemaError, match="abstain_reason"):
        _answered(abstain_reason="low_score")


def test_answered_needs_text():
    with pytest.raises(SchemaError, match="non-empty"):
        _answered(answer="  ")


def test_abstained_needs_valid_reason_and_no_citations():
    ok = RAGResult("abstained", "", [], [_ev(1)], "low_score", {})
    assert ok.status == "abstained"
    with pytest.raises(SchemaError, match="abstain_reason"):
        RAGResult("abstained", "", [], [], None, {})
    with pytest.raises(SchemaError, match="abstain_reason"):
        RAGResult("abstained", "", [], [], "dunno", {})
    with pytest.raises(SchemaError, match="must not cite"):
        RAGResult("abstained", "", ["IMG-01"], [_ev(1)], "unsupported", {})


def test_bad_status_mode_and_method():
    with pytest.raises(SchemaError, match="status"):
        _answered(status="ok")
    with pytest.raises(SchemaError, match="mode"):
        _answered(mode="rag")
    with pytest.raises(SchemaError, match="citation_method"):
        _answered(citation_method="guess")


def test_negative_latency_rejected():
    with pytest.raises(SchemaError, match="latency"):
        _answered(latency_ms={"total": -1.0})


def test_no_rag_result_without_evidence():
    res = RAGResult("answered", "Paris", [], [], None, {"generation": 10.0}, mode="no_rag")
    assert res.cited_image_ids == []


def test_rag_result_json_roundtrip():
    res = _answered()
    restored = RAGResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert restored == res
    assert isinstance(restored.evidence[0], Evidence)


def test_from_dict_rejects_unknown_and_missing():
    d = _answered().to_dict()
    d["extra"] = 1
    with pytest.raises(SchemaError, match="unknown keys"):
        RAGResult.from_dict(d)
    d = _answered().to_dict()
    del d["answer"]
    with pytest.raises(SchemaError):
        RAGResult.from_dict(d)


# ------------------------------------------------------------------ ImageRecord


def _img(**kw) -> ImageRecord:
    base = dict(
        image_id="coco_000000000139",
        file="images/coco_000000000139.jpg",
        source_dataset="coco_val2017",
        source_url="http://images.cocodataset.org/val2017/000000000139.jpg",
        license="Attribution-NonCommercial-ShareAlike License",
        width=640,
        height=426,
    )
    base.update(kw)
    return ImageRecord(**base)


def test_image_record_valid_roundtrip():
    rec = _img(caption="a room", scene_id=None)
    assert ImageRecord.from_dict(rec.to_dict()) == rec


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"source_dataset": "flickr"}, "source_dataset"),
        ({"image_id": "textvqa_abc"}, "must start with"),
        ({"file": "/content/data/images/x.jpg"}, "relative POSIX"),
        ({"file": "images\\x.jpg"}, "relative POSIX"),
        ({"file": "../x.jpg"}, "relative POSIX"),
        ({"license": ""}, "license"),
        ({"source_url": " "}, "source_url"),
        ({"width": 0}, "width/height"),
    ],
)
def test_image_record_invalid(kw, message):
    with pytest.raises(SchemaError, match=message):
        _img(**kw)


def test_textvqa_record():
    rec = _img(
        image_id="textvqa_0054c91397f2fe05",
        file="images/textvqa_0054c91397f2fe05.jpg",
        source_dataset="textvqa_val",
        license="CC BY 4.0",
    )
    assert rec.source_dataset == "textvqa_val"


# ------------------------------------------------------------------ EvalQuestion


def test_eval_question_types():
    q = EvalQuestion("T001", "answerable", "What brand is the laptop?", ["apple"], ["coco_1"])
    assert not q.should_abstain and not q.verified_by_human
    EvalQuestion("T061", "unanswerable", "What is the dog's name?", should_abstain=True)
    EvalQuestion("T081", "distractor", "Why is the purple elephant flying?", should_abstain=True)


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"type": "answerable", "gold_answers": []}, "gold_answers"),
        ({"type": "answerable", "gold_image_ids": []}, "gold_image_ids"),
        ({"type": "answerable", "should_abstain": True}, "cannot abstain"),
        ({"type": "unanswerable", "gold_answers": [], "should_abstain": False}, "should_abstain"),
        ({"type": "unanswerable", "should_abstain": True}, "must not have gold_answers"),
        ({"type": "other"}, "type must be"),
        ({"question": ""}, "question is required"),
    ],
)
def test_eval_question_invalid(kw, message):
    base = dict(qid="T001", type="answerable", question="q?", gold_answers=["a"], gold_image_ids=["coco_1"])
    base.update(kw)
    with pytest.raises(SchemaError, match=message):
        EvalQuestion(**base)
