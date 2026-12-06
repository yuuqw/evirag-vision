"""Citation checking and post-hoc attachment (part of Gate 3).

For every sentence of the generated answer:
  * citations emitted by the model are kept only if they refer to evidence in
    the context AND that evidence supports the sentence;
  * a sentence without a valid supporting citation gets citations attached
    post hoc: every context evidence that entails it (NLI) or lexically
    contains the answer, best first, at most ``max_posthoc``.
A sentence is supported when it ends up with at least one citation.
``method`` records whether the final citations came from the model or post hoc.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from evirag.evidence.text import evidence_premise, lexical_support, make_claim, sanitize
from evirag.schemas import CITE_IN_TEXT_RE, Evidence

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ANY_CITE = re.compile(r"\[?\s*IMG-\d+\s*\]?", re.IGNORECASE)
_WS = re.compile(r"\s+")


class NliModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


@dataclass
class SentenceSupport:
    text: str
    model_citations: list[str]
    citations: list[str]
    method: str | None  # model | posthoc | None (unsupported)
    entailment: dict[str, float]
    lexical: list[str]

    @property
    def supported(self) -> bool:
        return bool(self.citations)


@dataclass
class CitationOutcome:
    answer: str
    citations: list[str]
    method: str | None
    sentences: list[SentenceSupport] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)

    @property
    def supported(self) -> bool:
        return bool(self.sentences) and all(s.supported for s in self.sentences)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "method": self.method,
            "supported": self.supported,
            "invalid_citations": self.invalid_citations,
            "sentences": [
                {
                    "text": s.text,
                    "model_citations": s.model_citations,
                    "citations": s.citations,
                    "method": s.method,
                    "entailment": s.entailment,
                    "lexical": s.lexical,
                }
                for s in self.sentences
            ],
        }


def strip_citations(text: str) -> str:
    return _WS.sub(" ", _ANY_CITE.sub(" ", text)).strip(" ,;")


def fill_citation_only(raw_answer: str, evidence: list[Evidence]) -> str | None:
    """Answer text for an output made only of citations, e.g. "[IMG-01]".

    FLAN-T5 often answers by pointing at the evidence instead of writing the
    answer. The cited evidence's VQA answer (the targeted answer to this very
    question) becomes the text: "[IMG-01]" -> "blue [IMG-01]". The first cited ID
    that is in the context and has a VQA answer is used; None otherwise (no
    citation, real text present, or nothing to fill from). Gate 3 then checks
    the filled answer like any other.
    """
    if strip_citations(raw_answer):
        return None
    by_id = {ev.cite_id: ev for ev in evidence}
    for cid in CITE_IN_TEXT_RE.findall(raw_answer):
        ev = by_id.get(cid)
        if ev is not None and ev.vqa_answer.strip():
            return f"{sanitize(ev.vqa_answer, 80)} [{cid}]"
    return None


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if strip_citations(s)]


def attach_citations(
    question: str,
    raw_answer: str,
    evidence: list[Evidence],
    nli: NliModel,
    threshold: float,
    max_posthoc: int = 2,
) -> CitationOutcome:
    by_id = {ev.cite_id: ev for ev in evidence}
    sentences = split_sentences(raw_answer)

    # One NLI batch for all (evidence, sentence) pairs.
    claims = [make_claim(question, strip_citations(s)) for s in sentences]
    pairs = [(evidence_premise(ev), claim) for claim in claims for ev in evidence]
    probs = nli.predict(pairs) if pairs else []

    invalid: list[str] = []
    results: list[SentenceSupport] = []
    for si, sentence in enumerate(sentences):
        bare = strip_citations(sentence)
        entail = {
            ev.cite_id: round(probs[si * len(evidence) + ei]["entailment"], 4) for ei, ev in enumerate(evidence)
        }
        lexical = [ev.cite_id for ev in evidence if lexical_support(bare, ev)]

        def supports(cid: str) -> bool:
            return entail.get(cid, 0.0) >= threshold or cid in lexical  # noqa: B023

        emitted = list(dict.fromkeys(CITE_IN_TEXT_RE.findall(sentence)))
        invalid.extend(c for c in emitted if c not in by_id)
        model_ok = [c for c in emitted if c in by_id and supports(c)]
        if model_ok:
            results.append(SentenceSupport(bare, emitted, model_ok, "model", entail, lexical))
            continue
        ranked = sorted(by_id, key=lambda c: (c in lexical, entail.get(c, 0.0)), reverse=True)
        posthoc = [c for c in ranked if supports(c)][:max_posthoc]
        results.append(SentenceSupport(bare, emitted, posthoc, "posthoc" if posthoc else None, entail, lexical))

    citations = list(dict.fromkeys(c for s in results for c in s.citations))
    methods = {s.method for s in results if s.method}
    method = None if not methods else ("model" if methods == {"model"} else "posthoc")
    answer = " ".join(
        s.text + "".join(f" [{c}]" for c in s.citations) if s.citations else s.text for s in results
    )
    return CitationOutcome(answer, citations, method, results, list(dict.fromkeys(invalid)))
