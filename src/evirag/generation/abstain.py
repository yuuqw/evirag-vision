"""The abstention gates as small pure functions.

Gate 0 (question):   asks for a fact no photo shows (name, age...) -> not_visual  (``evirag.generation.nonvisual``)
Gate 1 (retrieval):  best gate-1 score (CLIP cosine, or rerank score) < tau_retrieval  -> low_score
Gate 2 (evidence):   see ``evirag.evidence.contradiction``      -> contradiction | insufficient
Gate 3 (answer):     model says INSUFFICIENT_EVIDENCE / empty     -> insufficient
                     a sentence has no supporting citation        -> unsupported
"""

from __future__ import annotations

from evirag.generation.citation import CitationOutcome, strip_citations
from evirag.schemas import ABSTAIN_INSUFFICIENT, ABSTAIN_LOW_SCORE, ABSTAIN_UNSUPPORTED

ABSTAIN_MESSAGES = {
    "not_visual": "Câu hỏi về thông tin không thể thấy trong ảnh (tên, tuổi, số điện thoại, chủ sở hữu, nơi/ngày chụp).",
    "low_score": "Không tìm thấy ảnh đủ liên quan trong kho tri thức.",
    "contradiction": "Bằng chứng mâu thuẫn nhau, không thể trả lời chắc chắn.",
    "insufficient": "Bằng chứng không đủ để trả lời câu hỏi.",
    "unsupported": "Câu trả lời sinh ra không được bằng chứng hỗ trợ.",
}


def gate1_retrieval(itm_scores: list[float], tau: float) -> str | None:
    if not itm_scores or max(itm_scores) < tau:
        return ABSTAIN_LOW_SCORE
    return None


def is_insufficient(raw_answer: str, token: str) -> bool:
    bare = strip_citations(raw_answer)
    return not bare or token.lower() in raw_answer.lower().replace(" ", "_")


def gate3_answer(raw_answer: str, outcome: CitationOutcome | None, token: str) -> str | None:
    if is_insufficient(raw_answer, token):
        return ABSTAIN_INSUFFICIENT
    if outcome is None or not outcome.supported:
        return ABSTAIN_UNSUPPORTED
    return None
