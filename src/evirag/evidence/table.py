"""Evidence table: one row per retrieved image with scores, caption, VQA answer, source."""

from __future__ import annotations

from dataclasses import dataclass

from evirag.schemas import Evidence, ImageRecord, make_cite_id


@dataclass
class Candidate:
    image_id: str
    clip_score: float
    itm_score: float = 0.0


def build_evidence(
    candidates: list[Candidate],
    records: dict[str, ImageRecord],
    vqa_question: str = "",
    vqa_answers: list[str] | None = None,
) -> list[Evidence]:
    """Turn ranked candidates into ``Evidence`` rows with IDs IMG-01, IMG-02, ...

    Cite IDs follow the given order (rank order after rerank).
    """
    answers = vqa_answers if vqa_answers is not None else [""] * len(candidates)
    if len(answers) != len(candidates):
        raise ValueError("one VQA answer per candidate is required")
    rows = []
    for pos, (cand, answer) in enumerate(zip(candidates, answers), start=1):
        rec = records[cand.image_id]
        rows.append(
            Evidence(
                cite_id=make_cite_id(pos),
                image_id=cand.image_id,
                clip_score=float(cand.clip_score),
                itm_score=float(cand.itm_score),
                caption=rec.caption,
                vqa_question=vqa_question if answer else "",
                vqa_answer=answer,
                ocr_text=rec.ocr_text,
                source_url=rec.source_url,
            )
        )
    return rows


TABLE_COLUMNS = ["ID", "image_id", "CLIP", "ITM", "caption", "VQA answer", "OCR", "source"]


def evidence_rows(evidence: list[Evidence]) -> list[list]:
    return [
        [
            ev.cite_id,
            ev.image_id,
            round(ev.clip_score, 4),
            round(ev.itm_score, 4),
            ev.caption,
            ev.vqa_answer,
            ev.ocr_text,
            ev.source_url,
        ]
        for ev in evidence
    ]


def format_table(evidence: list[Evidence], width: int = 40) -> str:
    """Plain-text table for notebooks and logs."""

    def cut(text: str) -> str:
        text = str(text)
        return text if len(text) <= width else text[: width - 1] + "…"

    header = f"{'ID':<7} {'image_id':<18} {'CLIP':>6} {'ITM':>6}  {'caption':<{width}}  {'answer':<14} source"
    lines = [header, "-" * len(header)]
    for ev in evidence:
        lines.append(
            f"{ev.cite_id:<7} {ev.image_id:<18} {ev.clip_score:>6.3f} {ev.itm_score:>6.3f}  "
            f"{cut(ev.caption):<{width}}  {cut(ev.vqa_answer)[:14]:<14} {ev.source_url}"
        )
    return "\n".join(lines)
