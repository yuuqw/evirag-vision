"""End-to-end online pipeline and the two baselines.

    question
     -> CLIP text encoder -> FAISS top-k
     -> BLIP-ITM rerank -> top-n
     -> Gate 1 (low_score)
     -> targeted VQA on each kept image -> evidence table
     -> Gate 2 (contradiction / insufficient)
     -> context builder (token budget) -> FLAN-T5
     -> Gate 3 (citations + NLI entailment)
     -> RAGResult + trace

Models are injected as components so tests can use fakes; ``from_config``
loads the real ones once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from evirag.config import Config
from evirag.evidence.contradiction import check_evidence
from evirag.evidence.table import Candidate, build_evidence
from evirag.evidence.vqa import build_vqa_question
from evirag.generation.abstain import gate1_retrieval, gate3_answer, is_insufficient
from evirag.generation.citation import attach_citations, strip_citations
from evirag.generation.context import build_context, build_no_rag_prompt
from evirag.runtime import Timer
from evirag.schemas import (
    ABSTAIN_INSUFFICIENT,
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


@dataclass
class PipelineOutput:
    result: RAGResult
    trace: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- pipeline


class EviRAGPipeline:
    def __init__(self, cfg: Config, components: Components):
        self.cfg = cfg
        self.c = components

    @classmethod
    def from_config(cls, cfg: Config) -> EviRAGPipeline:
        """Load every model once (GPU if available)."""
        from evirag.data.store import ImageStore, load_metadata
        from evirag.evidence.nli import NliScorer
        from evirag.evidence.vqa import BlipVqa
        from evirag.generation.generator import FlanT5Generator
        from evirag.retrieval.clip_index import ClipRetriever
        from evirag.retrieval.rerank import BlipItmReranker

        records = load_metadata(cfg)
        components = Components(
            retriever=ClipRetriever.from_config(cfg),
            reranker=BlipItmReranker.from_config(cfg),
            vqa=BlipVqa.from_config(cfg),
            generator=FlanT5Generator.from_config(cfg),
            nli=NliScorer.from_config(cfg),
            images=ImageStore(cfg.paths.local_data_dir, records),
            records=records,
        )
        return cls(cfg, components)

    # ------------------------------------------------------------------ public

    def run(self, question: str, mode: str = "full_rag") -> PipelineOutput:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        question = " ".join(question.split())
        if not question:
            raise ValueError("empty question")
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

    def _full_rag(self, question: str) -> PipelineOutput:
        cfg, c = self.cfg, self.c
        timer = Timer()
        trace: dict[str, Any] = {"question": question}

        # 1. retrieval
        with timer.step("retrieval"):
            hits = c.retriever.search(question, cfg.retrieval.faiss_top_k)
        with timer.step("load_images"):
            images = c.images.load_many([i for i, _ in hits])

        # 2. rerank
        with timer.step("rerank"):
            itm = c.reranker.score(question, images) if hits else []
        ranked = sorted(
            (Candidate(i, s, t) for (i, s), t in zip(hits, itm)), key=lambda cand: cand.itm_score, reverse=True
        )
        trace["candidates"] = [vars(cand) for cand in ranked]
        top = ranked[: cfg.retrieval.rerank_top_n]
        image_by_id = {i: img for (i, _), img in zip(hits, images)}

        # Gate 1
        reason = gate1_retrieval([cand.itm_score for cand in top], cfg.gates.tau_retrieval)
        if reason:
            evidence = build_evidence(top, c.records)
            return self._abstain(reason, evidence, timer, trace, gate="gate1")

        # 3. targeted VQA on the images good enough to be evidence (top-1 always kept)
        kept = [cand for k, cand in enumerate(top) if k == 0 or cand.itm_score >= cfg.evidence.min_itm]
        vqa_question = build_vqa_question(question)
        with timer.step("vqa"):
            answers = c.vqa.answer([image_by_id[cand.image_id] for cand in kept], [vqa_question] * len(kept))
        evidence = build_evidence(kept, c.records, vqa_question, answers)
        trace["vqa_question"] = vqa_question

        # Gate 2
        with timer.step("gate2"):
            report = check_evidence(
                evidence,
                c.nli,
                cfg.gates.contradiction_min,
                {i: r.scene_id for i, r in c.records.items()},
            )
        trace["gate2"] = report.to_dict()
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


__all__ = ["Components", "EviRAGPipeline", "PipelineOutput"]
