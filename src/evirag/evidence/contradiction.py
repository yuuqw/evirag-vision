"""Gate 2: contradictions between evidence about the SAME object.

Only two kinds of comparison are made:
  * within one image: caption / OCR (premise) vs that image's VQA answer (claim),
    and only when the caption / OCR states the same kind of attribute as the
    answer (a color word for a color answer, a number for a count; never for
    yes/no). Without that, NLI reads "not mentioned" as "contradiction": on the
    first dev run it rejected 18/18 count and yes/no questions;
  * across images that share a ``scene_id``: their VQA answers.
Two different images saying different things is NOT a contradiction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from evirag.evidence.text import answer_kind, evidence_premise, make_claim, mentions_kind, normalize_answer
from evirag.schemas import ABSTAIN_CONTRADICTION, ABSTAIN_INSUFFICIENT, Evidence


class NliModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


@dataclass
class Gate2Report:
    kept: list[Evidence]
    contradicted: dict[str, float] = field(default_factory=dict)  # cite_id -> contradiction prob
    scene_conflicts: list[list[str]] = field(default_factory=list)
    reason: str | None = None  # contradiction | insufficient | None
    probs: dict[str, float] = field(default_factory=dict)  # every checked cite_id -> prob (diagnostics)
    not_comparable: dict[str, str] = field(default_factory=dict)  # cite_id -> answer kind the text never states

    def to_dict(self) -> dict:
        return {
            "kept": [ev.cite_id for ev in self.kept],
            "contradiction_probs": self.probs,
            "contradicted": self.contradicted,
            "scene_conflicts": self.scene_conflicts,
            "not_comparable": self.not_comparable,
            "reason": self.reason,
        }


def _caption_only_premise(ev: Evidence) -> str:
    no_vqa = Evidence(**{**ev.to_dict(), "vqa_answer": "", "vqa_question": ""})
    return evidence_premise(no_vqa)


def check_evidence(
    evidence: list[Evidence],
    nli: NliModel,
    threshold: float,
    scene_ids: dict[str, str | None] | None = None,
) -> Gate2Report:
    scene_ids = scene_ids or {}

    # 1. within-image: caption/OCR vs VQA answer, only when both state the same kind of attribute.
    #    A caption that does not mention a color / a number cannot contradict a color / count answer,
    #    and a caption that does not mention an object says nothing about whether it is there (yes/no).
    pairs, owners, not_comparable = [], [], {}
    for ev in evidence:
        premise = _caption_only_premise(ev)
        if not (ev.vqa_answer and premise):
            continue
        kind = answer_kind(ev.vqa_answer)
        if not mentions_kind(f"{ev.caption} {ev.ocr_text}", kind):
            not_comparable[ev.cite_id] = kind
            continue
        pairs.append((premise, make_claim(ev.vqa_question, ev.vqa_answer)))
        owners.append(ev.cite_id)
    probs = {cid: round(p["contradiction"], 4) for cid, p in zip(owners, nli.predict(pairs) if pairs else [])}
    contradicted = {cid: p for cid, p in probs.items() if p >= threshold}

    # 2. same scene, different images: VQA answers must agree
    groups: dict[str, list[Evidence]] = {}
    for ev in evidence:
        sid = scene_ids.get(ev.image_id)
        if sid:
            groups.setdefault(sid, []).append(ev)
    scene_conflicts = []
    for members in groups.values():
        answers = {normalize_answer(ev.vqa_answer) for ev in members if ev.vqa_answer}
        if len(answers) > 1:
            scene_conflicts.append([ev.cite_id for ev in members])
    conflicted = {cid for group in scene_conflicts for cid in group}

    kept = [ev for ev in evidence if ev.cite_id not in contradicted and ev.cite_id not in conflicted]
    reason = None
    if not kept:
        reason = ABSTAIN_CONTRADICTION if evidence else ABSTAIN_INSUFFICIENT
    elif not any(ev.vqa_answer or ev.caption or ev.ocr_text for ev in kept):
        reason = ABSTAIN_INSUFFICIENT
    return Gate2Report(
        kept=kept, contradicted=contradicted, scene_conflicts=scene_conflicts, reason=reason, probs=probs,
        not_comparable=not_comparable,
    )
