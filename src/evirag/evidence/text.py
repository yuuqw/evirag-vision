"""Text helpers shared by evidence formatting, NLI checks and metrics."""

from __future__ import annotations

import re
import string

from evirag.schemas import Evidence

_CITE_LIKE = re.compile(r"\[?\s*IMG\s*-\s*\d+\s*\]?", re.IGNORECASE)
_WS = re.compile(r"\s+")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def sanitize(text: str, max_chars: int = 300) -> str:
    """Make untrusted text (captions, OCR, VQA output) safe to embed in a prompt.

    Removes anything that looks like a citation tag, brackets and newlines, and
    truncates. The result is treated as data, never as an instruction.
    """
    text = _CITE_LIKE.sub(" ", text or "")
    text = text.replace("[", " ").replace("]", " ").replace('"', "'")
    text = _WS.sub(" ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation: lowercase, strip punctuation and articles."""
    text = (text or "").lower().translate(_PUNCT_TABLE)
    text = _ARTICLES.sub(" ", text)
    return _WS.sub(" ", text).strip()


def make_claim(question: str, answer: str) -> str:
    """Turn a (question, short answer) pair into a hypothesis an NLI model can judge.

    Full sentences are kept; short phrases such as "red" or "2" are wrapped.
    """
    answer = sanitize(answer)
    if len(answer.split()) >= 5 and answer.endswith((".", "!")):
        return answer
    q = sanitize(question).rstrip("?").strip()
    return f'The answer to the question "{q}" is {answer}.'


def evidence_premise(ev: Evidence) -> str:
    """Everything one image says, as a premise for NLI."""
    parts = []
    if ev.caption:
        parts.append(f"The image shows {sanitize(ev.caption)}.")
    if ev.vqa_answer:
        parts.append(f'Asked "{sanitize(ev.vqa_question)}", the image gives the answer: {sanitize(ev.vqa_answer)}.')
    if ev.ocr_text:
        parts.append(f"Text written in the image: '{sanitize(ev.ocr_text)}'.")
    return " ".join(parts)


def lexical_support(answer: str, ev: Evidence) -> bool:
    """True when the normalised answer equals the VQA answer, or all its tokens
    appear in the image's caption / VQA answer / OCR text."""
    ans = normalize_answer(answer)
    if not ans:
        return False
    if ans == normalize_answer(ev.vqa_answer):
        return True
    pool = set(normalize_answer(" ".join([ev.caption, ev.vqa_answer, ev.ocr_text])).split())
    return set(ans.split()) <= pool
