"""Evidence table: one row per retrieved image with scores, caption, VQA answer, source."""

from __future__ import annotations

from dataclasses import dataclass

from evirag.schemas import Evidence, ImageRecord, make_cite_id


@dataclass
class Candidate:
    image_id: str
    clip_score: float
    itm_score: float = 0.0
    text_score: float | None = None  # cross-encoder over caption + OCR (bonus text rerank)
    rank_score: float | None = None  # what the candidate is ranked by when text rerank is on

    @property
    def score(self) -> float:
        return self.rank_score if self.rank_score is not None else self.itm_score


def build_evidence(
    candidates: list[Candidate],
    records: dict[str, ImageRecord],
    vqa_question: str = "",
    vqa_answers: list[str] | None = None,
    use_ocr: bool = True,
) -> list[Evidence]:
    """Turn ranked candidates into ``Evidence`` rows with IDs IMG-01, IMG-02, ...

    Cite IDs follow the given order (rank order after rerank). ``use_ocr=False``
    leaves OCR text out of the evidence (ablation).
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
                ocr_text=rec.ocr_text if use_ocr else "",
                source_url=rec.source_url,
                text_score=None if cand.text_score is None else round(float(cand.text_score), 6),
                rank_score=None if cand.rank_score is None else round(float(cand.rank_score), 6),
            )
        )
    return rows


TABLE_COLUMNS = ["ID", "image_id", "CLIP", "ITM", "Text", "caption", "VQA answer", "OCR", "source"]


def evidence_rows(evidence: list[Evidence]) -> list[list]:
    return [
        [
            ev.cite_id,
            ev.image_id,
            round(ev.clip_score, 4),
            round(ev.itm_score, 4),
            "" if ev.text_score is None else round(ev.text_score, 4),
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

    header = (f"{'ID':<7} {'image_id':<26} {'CLIP':>6} {'ITM':>6} {'Text':>6}  {'caption':<{width}}  "
              f"{'answer':<14} {'OCR':<20}")
    lines = [header, "-" * len(header)]
    for ev in evidence:
        text = "" if ev.text_score is None else f"{ev.text_score:.3f}"
        lines.append(
            f"{ev.cite_id:<7} {ev.image_id:<26} {ev.clip_score:>6.3f} {ev.itm_score:>6.3f} {text:>6}  "
            f"{cut(ev.caption):<{width}}  {cut(ev.vqa_answer)[:14]:<14} {cut(ev.ocr_text)[:20]:<20}"
        )
    return "\n".join(lines)
