"""Gate 2: contradictions between evidence about the SAME object.

Only two kinds of comparison are made:
  * within one image: caption / OCR (premise) vs that image's VQA answer (claim);
  * across images that share a ``scene_id``: their VQA answers.
Two different images saying different things is NOT a contradiction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from evirag.evidence.text import evidence_premise, make_claim, normalize_answer
from evirag.schemas import ABSTAIN_CONTRADICTION, ABSTAIN_INSUFFICIENT, Evidence


class NliModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


@dataclass
class Gate2Report:
    kept: list[Evidence]
    contradicted: dict[str, float] = field(default_factory=dict)  # cite_id -> contradiction prob
    scene_conflicts: list[list[str]] = field(default_factory=list)
    reason: str | None = None  # contradiction | insufficient | None

    def to_dict(self) -> dict:
        return {
            "kept": [ev.cite_id for ev in self.kept],
            "contradicted": self.contradicted,
            "scene_conflicts": self.scene_conflicts,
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

    # 1. within-image: caption/OCR vs VQA answer
    pairs, owners = [], []
    for ev in evidence:
        premise = _caption_only_premise(ev)
        if ev.vqa_answer and premise:
            pairs.append((premise, make_claim(ev.vqa_question, ev.vqa_answer)))
            owners.append(ev.cite_id)
    contradicted = {
        cid: round(p["contradiction"], 4)
        for cid, p in zip(owners, nli.predict(pairs))
        if p["contradiction"] >= threshold
    }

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
    return Gate2Report(kept=kept, contradicted=contradicted, scene_conflicts=scene_conflicts, reason=reason)
