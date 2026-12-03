import pytest

from evirag.config import load_config
from evirag.pipeline import Components, EviRAGPipeline
from fakes import FakeGenerator, FakeImages, FakeNli, FakeReranker, FakeRetriever, FakeVqa, make_records

BUS, GIRAFFE, SURF, FOOD = (f"coco_{k:012d}" for k in range(1, 5))


def make_pipe(itm, answers, output, contradictions=None, overrides=None, hits=None):
    cfg = load_config(env={}, overrides=overrides or {})
    hits = hits or [(BUS, 0.31), (GIRAFFE, 0.29), (SURF, 0.25), (FOOD, 0.2)]
    gen = FakeGenerator(output)
    vqa = FakeVqa(answers)
    comps = Components(
        retriever=FakeRetriever(hits),
        reranker=FakeReranker(itm),
        vqa=vqa,
        generator=gen,
        nli=FakeNli(contradictions),
        images=FakeImages(),
        records=make_records(),
    )
    return EviRAGPipeline(cfg, comps), gen, vqa


ITM = {BUS: 0.95, GIRAFFE: 0.10, SURF: 0.05, FOOD: 0.02}


def test_full_rag_answer_with_model_citation():
    pipe, gen, vqa = make_pipe(ITM, {BUS: "red"}, "red [IMG-01]")
    out = pipe.run("What color is the double decker bus?")
    r = out.result
    assert r.status == "answered"
    assert r.citations == ["IMG-01"]
    assert r.cited_image_ids == [BUS]
    assert r.citation_method == "model"
    assert "[IMG-01]" in r.answer
    # only the top image passes evidence.min_itm, so VQA ran on it alone
    assert vqa.calls == [([BUS], ["What color is the double decker bus?"])]
    assert "[IMG-01] caption: a red double decker bus" in gen.prompts[0]
    assert {"retrieval", "rerank", "vqa", "generation", "total"} <= set(r.latency_ms)


def test_posthoc_citation_when_model_omits_it():
    pipe, _, _ = make_pipe(ITM, {BUS: "red"}, "red")
    r = pipe.run("What color is the bus?").result
    assert r.status == "answered"
    assert r.citations == ["IMG-01"]
    assert r.citation_method == "posthoc"
    assert r.answer == "red [IMG-01]"


def test_gate1_low_score_abstains_before_vqa():
    low = {k: 0.1 for k in ITM}
    pipe, gen, vqa = make_pipe(low, {}, "anything")
    out = pipe.run("What is the name of the pilot's dog?")
    assert out.result.status == "abstained"
    assert out.result.abstain_reason == "low_score"
    assert out.trace["abstained_at"] == "gate1"
    assert vqa.calls == [] and gen.prompts == []
    assert len(out.result.evidence) == 5 - 1  # 4 candidates available, all shown, no citations


def test_gate2_contradiction_on_same_image():
    pipe, gen, _ = make_pipe(ITM, {BUS: "blue"}, "blue [IMG-01]", contradictions={("red", "blue")})
    out = pipe.run("What color is the bus?")
    assert out.result.abstain_reason == "contradiction"
    assert out.trace["gate2"]["contradicted"] == {"IMG-01": 0.95}
    assert gen.prompts == []


def test_different_images_disagreeing_is_not_contradiction():
    itm = {BUS: 0.9, GIRAFFE: 0.8, SURF: 0.05, FOOD: 0.02}
    pipe, _, _ = make_pipe(itm, {BUS: "2", GIRAFFE: "3"}, "2 [IMG-01]")
    out = pipe.run("How many are there?")
    assert out.trace["gate2"]["kept"] == ["IMG-01", "IMG-02"]
    assert out.result.status in ("answered", "abstained")
    assert out.result.abstain_reason != "contradiction"


def test_gate3_insufficient_token():
    pipe, _, _ = make_pipe(ITM, {BUS: "red"}, "INSUFFICIENT_EVIDENCE")
    r = pipe.run("Who is driving the bus?").result
    assert r.status == "abstained" and r.abstain_reason == "insufficient"


def test_gate3_unsupported_answer():
    pipe, _, _ = make_pipe(ITM, {BUS: "red"}, "green [IMG-01]")
    out = pipe.run("What color is the bus?")
    assert out.result.abstain_reason == "unsupported"
    assert out.trace["citation"]["sentences"][0]["citations"] == []


def test_hallucinated_citation_is_dropped():
    pipe, _, _ = make_pipe(ITM, {BUS: "red"}, "red [IMG-07]")
    out = pipe.run("What color is the bus?")
    r = out.result
    assert r.status == "answered"
    assert r.citations == ["IMG-01"] and r.citation_method == "posthoc"
    assert out.trace["citation"]["invalid_citations"] == ["IMG-07"]


def test_context_budget_drops_lowest_itm_evidence():
    itm = {BUS: 0.9, GIRAFFE: 0.8, SURF: 0.7, FOOD: 0.6}
    pipe, gen, _ = make_pipe(itm, {BUS: "red", GIRAFFE: "2", SURF: "board", FOOD: "rice"}, "red [IMG-01]",
                             overrides={"generation.max_context_tokens": 75})
    out = pipe.run("What color is the bus?")
    ctx = out.trace["context"]
    assert ctx["n_tokens"] <= 75
    assert ctx["included"][0] == "IMG-01"
    assert ctx["dropped"] and ctx["dropped"][0] == "IMG-04"
    assert all(ev.cite_id in ctx["included"] for ev in out.result.evidence)


def test_no_rag_and_retrieval_only_modes():
    pipe, gen, _ = make_pipe(ITM, {}, "Paris")
    r = pipe.run("What is the capital of France?", mode="no_rag").result
    assert r.mode == "no_rag" and r.answer == "Paris" and r.evidence == []
    assert "Evidence" not in gen.prompts[-1]

    r = pipe.run("a red bus", mode="retrieval_only").result
    assert r.mode == "retrieval_only"
    assert r.citations == ["IMG-01"] and r.cited_image_ids == [BUS]
    assert "red double decker bus" in r.answer


def test_no_rag_strips_citation_tags():
    pipe, _, _ = make_pipe(ITM, {}, "Paris [IMG-01]")
    assert pipe.run("Capital of France?", mode="no_rag").result.answer == "Paris"


def test_bad_mode_and_empty_question():
    pipe, _, _ = make_pipe(ITM, {}, "x")
    with pytest.raises(ValueError):
        pipe.run("q?", mode="magic")
    with pytest.raises(ValueError):
        pipe.run("   ")


def test_result_roundtrip_after_pipeline():
    from evirag.schemas import RAGResult

    pipe, _, _ = make_pipe(ITM, {BUS: "red"}, "red [IMG-01]")
    r = pipe.run("What color is the bus?").result
    assert RAGResult.from_dict(r.to_dict()) == r
