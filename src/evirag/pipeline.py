"""End-to-end online pipeline and the two baselines.

    question
     -> CLIP text encoder -> FAISS top-k
     -> BLIP-ITM rerank (+ cross-encoder over caption/OCR text, bonus) -> top-n
     -> Gate 1 (low_score)
     -> targeted VQA on each kept image -> evidence table
     -> Gate 2 (contradiction / insufficient)
     -> context builder (token budget) -> FLAN-T5
     -> Gate 3 (citations + NLI entailment)
     -> RAGResult + trace

Models are injected as components so tests can use fakes. ``from_config``
registers the real ones in a ``ModelRegistry`` behind ``LazyModel`` proxies:
a model is loaded the first time a mode needs it (no_rag never loads CLIP or
BLIP), and ``preload(mode)`` loads exactly what a mode uses before timing.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Protocol

from evirag.config import Config
from evirag.evidence.contradiction import check_evidence
from evirag.evidence.table import Candidate, build_evidence
from evirag.evidence.vqa import build_vqa_question
from evirag.generation.abstain import gate1_retrieval, gate3_answer, is_insufficient
from evirag.generation.citation import attach_citations, fill_citation_only, strip_citations
from evirag.generation.context import build_context, build_no_rag_prompt
from evirag.generation.nonvisual import nonvisual_kind
from evirag.registry import LazyModel, ModelRegistry
from evirag.runtime import Timer
from evirag.schemas import (
    ABSTAIN_INSUFFICIENT,
    ABSTAIN_NOT_VISUAL,
    MODES,
    STATUS_ABSTAINED,
    STATUS_ANSWERED,
    ImageRecord,
    RAGResult,
)

# --------------------------------------------------------------------------- component protocols


class Retriever(Protocol):
    def search(self, text: str, k: int) -> list[tuple[str, float]]: ...


class Reranker(Protocol):
    def score(self, text: str, images: list) -> list[float]: ...


class VqaModel(Protocol):
    def answer(self, images: list, questions: list[str]) -> list[str]: ...


class Generator(Protocol):
    def count_tokens(self, text: str) -> int: ...
    def generate(self, prompt: str) -> str: ...


class NliModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


class TextReranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class ImageLoader(Protocol):
    def load_many(self, image_ids: list[str]) -> list: ...


@dataclass
class Components:
    retriever: Retriever
    reranker: Reranker
    vqa: VqaModel
    generator: Generator
    nli: NliModel
    images: ImageLoader
    records: dict[str, ImageRecord]
    text_reranker: TextReranker | None = None  # bonus; used when retrieval.use_text_rerank


@dataclass
class PipelineOutput:
    result: RAGResult
    trace: dict[str, Any] = field(default_factory=dict)


# Registry names of the models each mode can call (NLI is also used by the evaluator
# for groundedness, so evaluation preloads it for every mode).
MODE_MODELS = {
    "no_rag": ["generator"],
    "retrieval_only": ["retriever"],
    "full_rag": ["retriever", "reranker", "text_reranker", "vqa", "nli", "generator"],
}


# --------------------------------------------------------------------------- pipeline


class EviRAGPipeline:
    def __init__(self, cfg: Config, components: Components, registry: ModelRegistry | None = None):
        self.cfg = cfg
        self.c = components
        self.registry = registry  # None when components are plain objects (tests)
        self._vqa_cache: OrderedDict[tuple[str, str], str] = OrderedDict()

    @classmethod
    def from_config(cls, cfg: Config) -> EviRAGPipeline:
        """Register every model lazily; nothing heavy is loaded here."""
        from evirag.data.store import ImageStore, load_metadata
        from evirag.evidence.nli import NliScorer
        from evirag.evidence.vqa import BlipVqa
        from evirag.generation.generator import FlanT5Generator
        from evirag.retrieval.clip_index import ClipRetriever
        from evirag.retrieval.rerank import BlipItmReranker
        from evirag.retrieval.text_rerank import CrossEncoderTextReranker

        from evirag.runtime import resolve_device

        records = load_metadata(cfg)
        registry = ModelRegistry(resolve_device(cfg.runtime.device))
        m = cfg.models
        registry.register("retriever", lambda: ClipRetriever.from_config(cfg), m.clip)
        registry.register("reranker", lambda: BlipItmReranker.from_config(cfg), m.itm)
        registry.register("vqa", lambda: BlipVqa.from_config(cfg), m.vqa)
        registry.register("generator", lambda: FlanT5Generator.from_config(cfg), m.generator)
        registry.register("nli", lambda: NliScorer.from_config(cfg), m.nli)
        if cfg.retrieval.use_text_rerank:
            registry.register("text_reranker", lambda: CrossEncoderTextReranker.from_config(cfg), m.text_reranker)
        components = Components(
            retriever=LazyModel(registry, "retriever"),
            reranker=LazyModel(registry, "reranker"),
            vqa=LazyModel(registry, "vqa"),
            generator=LazyModel(registry, "generator"),
            nli=LazyModel(registry, "nli"),
            images=ImageStore(cfg.paths.local_data_dir, records),
            records=records,
            text_reranker=LazyModel(registry, "text_reranker") if cfg.retrieval.use_text_rerank else None,
        )
        return cls(cfg, components, registry)

    def with_config(self, cfg: Config) -> EviRAGPipeline:
        """Same loaded models and registry, different thresholds/switches."""
        return EviRAGPipeline(cfg, self.c, self.registry)

    # ------------------------------------------------------------------ models / cache

    def preload(self, modes: list[str], extra: list[str] | None = None) -> None:
        """Load every model ``modes`` use, so load time never lands in a latency."""
        if self.registry is None:
            return
        wanted = [n for mode in modes for n in MODE_MODELS[mode]] + list(extra or [])
        self.registry.preload([n for n in dict.fromkeys(wanted) if n in self.registry.names()])

    def clear_caches(self) -> None:
        self._vqa_cache.clear()

    def _vqa_answers(self, image_ids: list[str], images: list, question: str, trace: dict) -> list[str]:
        """BLIP-VQA with an LRU cache on (image_id, question); misses are batched."""
        size = self.cfg.runtime.vqa_cache_size
        keys = [(i, question) for i in image_ids]
        misses = [k for k, key in enumerate(keys) if size == 0 or key not in self._vqa_cache]
        answers: dict[int, str] = {}
        if misses:
            fresh = self.c.vqa.answer([images[k] for k in misses], [question] * len(misses))
            answers.update(zip(misses, fresh))
        for k, key in enumerate(keys):
            if k in answers:
                if size:
                    self._vqa_cache[key] = answers[k]
                    self._vqa_cache.move_to_end(key)
                    while len(self._vqa_cache) > size:
                        self._vqa_cache.popitem(last=False)
            else:
                answers[k] = self._vqa_cache[key]
                self._vqa_cache.move_to_end(key)
        trace["vqa_cache_hits"] = len(keys) - len(misses)
        return [answers[k] for k in range(len(keys))]

    # ------------------------------------------------------------------ public

    def run(self, question: str, mode: str = "full_rag", image_ids: list[str] | None = None) -> PipelineOutput:
        """Answer ``question``.

        ``image_ids`` (full_rag only) skips CLIP retrieval and uses exactly these
        images as candidates ("oracle retrieval"). It measures the reading part
        alone, e.g. OCR on/off on TextVQA questions that do not identify their image.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        question = " ".join((question or "").split())
        if not question:
            raise ValueError("empty question")
        if len(question) > self.cfg.runtime.max_question_chars:
            raise ValueError(f"question longer than {self.cfg.runtime.max_question_chars} characters")
        if image_ids is not None:
            if mode != "full_rag":
                raise ValueError("image_ids is only supported in full_rag mode")
            unknown = [i for i in image_ids if i not in self.c.records]
            if unknown or not image_ids:
                raise ValueError(f"unknown or empty image_ids: {unknown}")
            return self._full_rag(question, oracle_ids=list(image_ids))
        return {"full_rag": self._full_rag, "retrieval_only": self._retrieval_only, "no_rag": self._no_rag}[mode](
            question
        )

    # ------------------------------------------------------------------ modes

    def _no_rag(self, question: str) -> PipelineOutput:
        timer = Timer()
        prompt = build_no_rag_prompt(question)
        with timer.step("generation"):
            raw = self.c.generator.generate(prompt)
        # No evidence exists in this mode, so any citation-like tag is meaningless.
        answer = strip_citations(raw) or "(no answer)"
        result = RAGResult(STATUS_ANSWERED, answer, [], [], None, timer.total(), mode="no_rag")
        return PipelineOutput(result, {"prompt": prompt, "raw_answer": raw})

    def _retrieval_only(self, question: str) -> PipelineOutput:
        """CLIP top-k and a template answer from the top image's caption."""
        timer = Timer()
        with timer.step("retrieval"):
            hits = self.c.retriever.search(question, self.cfg.retrieval.rerank_top_n)
        if not hits:
            result = RAGResult(STATUS_ABSTAINED, "", [], [], "low_score", timer.total(), mode="retrieval_only")
            return PipelineOutput(result, {"candidates": []})
        evidence = build_evidence([Candidate(i, s) for i, s in hits], self.c.records)
        top = evidence[0]
        caption = top.caption or "an image without caption"
        answer = f"The most relevant image shows {caption} [{top.cite_id}]."
        result = RAGResult(
            STATUS_ANSWERED, answer, [top.cite_id], evidence, None, timer.total(), mode="retrieval_only"
        )
        return PipelineOutput(result, {"candidates": [{"image_id": i, "clip": s} for i, s in hits]})

    def _full_rag(self, question: str, oracle_ids: list[str] | None = None) -> PipelineOutput:
        cfg, c = self.cfg, self.c
        timer = Timer()
        trace: dict[str, Any] = {"question": question}
        use_ocr = cfg.evidence.use_ocr

        # Gate 0: a fact no photo shows (name, age, phone number, owner, where/when taken). Checked first,
        # so no model runs: VQA would guess and Gate 3 could not tell the guess from a real answer.
        if cfg.gates.use_nonvisual:
            kind = nonvisual_kind(question)
            if kind:
                trace["nonvisual_kind"] = kind
                return self._abstain(ABSTAIN_NOT_VISUAL, [], timer, trace, gate="gate0")

        # 1. retrieval
        with timer.step("retrieval"):
            if oracle_ids is None:
                hits = c.retriever.search(question, cfg.retrieval.faiss_top_k)
            else:
                hits = [(i, 0.0) for i in oracle_ids]  # oracle: images given, no CLIP score
                trace["oracle_image_ids"] = oracle_ids
        with timer.step("load_images"):
            images = c.images.load_many([i for i, _ in hits])

        # 2. rerank: BLIP-ITM, optionally blended with the text cross-encoder (bonus)
        with timer.step("rerank"):
            itm = c.reranker.score(question, images) if hits else []
        candidates = [Candidate(i, s, t) for (i, s), t in zip(hits, itm)]
        if cfg.retrieval.use_text_rerank and c.text_reranker is not None and candidates:
            from evirag.retrieval.text_rerank import candidate_text, combine

            with timer.step("text_rerank"):
                passages = [candidate_text(c.records[cand.image_id], use_ocr) for cand in candidates]
                text_scores = c.text_reranker.score(question, passages)
            for cand, ts in zip(candidates, text_scores):
                cand.text_score = float(ts)
                cand.rank_score = combine(cand.itm_score, cand.text_score, cfg.retrieval.text_rerank_weight)
        ranked = sorted(candidates, key=lambda cand: cand.score, reverse=True)
        trace["clip_ranking"] = [i for i, _ in hits]  # before rerank (for Recall@K)
        trace["candidates"] = [{**vars(cand)} for cand in ranked]  # after rerank, best first
        top = ranked[: cfg.retrieval.rerank_top_n]
        trace["max_itm"] = max((cand.itm_score for cand in top), default=0.0)
        image_by_id = {i: img for (i, _), img in zip(hits, images)}

        # Gate 1. "clip": best CLIP cosine of the retrieved images (BLIP-ITM ranks well but its
        # probability for question-shaped text is too small to threshold). "rank": best rerank score.
        # Oracle runs are given their images (no CLIP score), so Gate 1 does not apply to them.
        trace["gate1_signal"] = cfg.gates.gate1_signal
        if oracle_ids is not None:
            gate1_scores, reason = None, None
        else:
            gate1_scores = ([s for _, s in hits] if cfg.gates.gate1_signal == "clip"
                            else [cand.score for cand in top])
            reason = gate1_retrieval(gate1_scores, cfg.gates.tau_retrieval)
        trace["gate1_score"] = max(gate1_scores, default=0.0) if gate1_scores is not None else None
        if reason:
            evidence = build_evidence(top, c.records, use_ocr=use_ocr)
            return self._abstain(reason, evidence, timer, trace, gate="gate1")

        # 3. targeted VQA on the images good enough to be evidence (top-1 always kept)
        kept = [cand for k, cand in enumerate(top) if k == 0 or cand.score >= cfg.evidence.min_itm]
        vqa_question = build_vqa_question(question)
        with timer.step("vqa"):
            answers = self._vqa_answers(
                [cand.image_id for cand in kept], [image_by_id[cand.image_id] for cand in kept], vqa_question, trace
            )
        evidence = build_evidence(kept, c.records, vqa_question, answers, use_ocr=use_ocr)
        trace["vqa_question"] = vqa_question

        # Gate 2 (switchable for the before/after comparison; diagnostics are always recorded)
        with timer.step("gate2"):
            report = check_evidence(
                evidence,
                c.nli,
                cfg.gates.contradiction_min,
                {i: r.scene_id for i, r in c.records.items()},
            )
        trace["gate2"] = report.to_dict()
        if not cfg.gates.use_contradiction:
            trace["gate2"]["disabled"] = True  # shows what Gate 2 WOULD have done
            report.kept, report.reason = evidence, None
        if report.reason:
            return self._abstain(report.reason, evidence, timer, trace, gate="gate2")

        # 4. context + generation
        ctx = build_context(
            question,
            report.kept,
            c.generator.count_tokens,
            cfg.generation.max_context_tokens,
            cfg.generation.insufficient_token,
        )
        trace["context"] = ctx.to_dict()
        trace["prompt"] = ctx.prompt
        if not ctx.included:
            return self._abstain(ABSTAIN_INSUFFICIENT, evidence, timer, trace, gate="context")
        with timer.step("generation"):
            raw = c.generator.generate(ctx.prompt)
        trace["raw_answer"] = raw
        if cfg.generation.fill_citation_only:
            filled = fill_citation_only(raw, ctx.included)
            if filled is not None:
                trace["answer_filled_from_citation"] = filled  # raw_answer keeps what the model wrote
                raw = filled

        # Gate 3
        outcome = None
        if not is_insufficient(raw, cfg.generation.insufficient_token):
            with timer.step("citation"):
                outcome = attach_citations(question, raw, ctx.included, c.nli, cfg.gates.nli_entailment_min)
            trace["citation"] = outcome.to_dict()
        reason = gate3_answer(raw, outcome, cfg.generation.insufficient_token)
        if reason:
            return self._abstain(reason, ctx.included, timer, trace, gate="gate3")

        assert outcome is not None
        result = RAGResult(
            STATUS_ANSWERED,
            outcome.answer,
            outcome.citations,
            ctx.included,
            None,
            timer.total(),
            citation_method=outcome.method,
            mode="full_rag",
        )
        return PipelineOutput(result, trace)

    def _abstain(self, reason: str, evidence, timer: Timer, trace: dict, gate: str) -> PipelineOutput:
        trace["abstained_at"] = gate
        result = RAGResult(STATUS_ABSTAINED, "", [], list(evidence), reason, timer.total(), mode="full_rag")
        return PipelineOutput(result, trace)


__all__ = ["MODE_MODELS", "Components", "EviRAGPipeline", "PipelineOutput"]
