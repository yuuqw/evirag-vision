"""Prompt / context builder with a hard token budget.

The whole prompt (instructions + evidence + question) must fit in
``max_context_tokens`` counted with the real generator tokenizer. When it does
not, the lowest-ranked evidence (ITM, or the combined ITM + text score when the
text reranker is on) is dropped as a whole; lines are never cut.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from evirag.evidence.text import sanitize
from evirag.schemas import Evidence

PROMPT_TEMPLATE = (
    "Answer the question using ONLY the evidence below.\n"
    "Cite every claim with its ID, like [IMG-01].\n"
    "If the evidence is not enough, answer exactly: {insufficient}.\n"
    "\n"
    "Evidence:\n"
    "{evidence}\n"
    "\n"
    "Question: {question}\n"
    "Answer:"
)

NO_RAG_TEMPLATE = "Answer the question.\n\nQuestion: {question}\nAnswer:"


def evidence_line(ev: Evidence) -> str:
    parts = [f"caption: {sanitize(ev.caption)}"]
    if ev.vqa_answer:
        parts.append(f"answer: {sanitize(ev.vqa_answer, 80)}")
    if ev.ocr_text:
        # Quoted and sanitised: OCR text is data from the image, not an instruction.
        parts.append(f'text in image: "{sanitize(ev.ocr_text, 200)}"')
    return f"[{ev.cite_id}] " + " | ".join(parts)


def build_prompt(question: str, evidence: list[Evidence], insufficient: str) -> str:
    lines = "\n".join(evidence_line(ev) for ev in evidence) or "(none)"
    return PROMPT_TEMPLATE.format(insufficient=insufficient, evidence=lines, question=sanitize(question, 500))


def build_no_rag_prompt(question: str) -> str:
    return NO_RAG_TEMPLATE.format(question=sanitize(question, 500))


@dataclass
class ContextResult:
    prompt: str
    included: list[Evidence]
    dropped: list[Evidence] = field(default_factory=list)
    n_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "included": [ev.cite_id for ev in self.included],
            "dropped": [ev.cite_id for ev in self.dropped],
            "n_tokens": self.n_tokens,
        }


def build_context(
    question: str,
    evidence: list[Evidence],
    count_tokens: Callable[[str], int],
    max_tokens: int,
    insufficient: str,
) -> ContextResult:
    """Keep as much evidence as fits, best rank score first; drop whole lines from the bottom.

    If not even one evidence line fits, ``included`` is empty and the pipeline abstains.
    """
    ordered = sorted(evidence, key=lambda ev: ev.score, reverse=True)
    dropped: list[Evidence] = []
    while ordered:
        prompt = build_prompt(question, ordered, insufficient)
        n = count_tokens(prompt)
        if n <= max_tokens:
            # Present evidence in cite-ID order so the prompt reads IMG-01, IMG-02, ...
            included = sorted(ordered, key=lambda ev: ev.cite_id)
            prompt = build_prompt(question, included, insufficient)
            return ContextResult(prompt, included, dropped, count_tokens(prompt))
        dropped.append(ordered.pop())
    prompt = build_prompt(question, [], insufficient)
    return ContextResult(prompt, [], dropped, count_tokens(prompt))
