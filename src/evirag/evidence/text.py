"""Text helpers shared by evidence formatting, NLI checks and metrics."""

from __future__ import annotations

import re
import string

from evirag.schemas import Evidence

_CITE_LIKE = re.compile(r"\[?\s*IMG\s*-\s*\d+\s*\]?", re.IGNORECASE)
_WS = re.compile(r"\s+")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
# "... in the photo with the clock and the car?" only says WHICH photo. Inside a one-image premise it
# is noise that pushes NLI towards "contradiction", so claims say "in the image" instead.
_PHOTO_WITH = re.compile(r"\s+(?:in|from|of)\s+the\s+(?:photo|image|picture)\s+with\b[^?]*", re.IGNORECASE)

COLOR_WORDS = frozenset({
    "red", "blue", "green", "yellow", "white", "black", "brown", "orange", "pink", "purple", "gray", "grey",
    "silver", "gold", "tan", "beige", "maroon", "navy",
})
NUMBER_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "couple", "pair", "several", "many", "few", "multiple", "dozen", "single", "lone", "both",
})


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


def core_question(question: str) -> str:
    """The question with its "in the photo with ..." identifier replaced by "in the image", no "?"."""
    q = _PHOTO_WITH.sub(" in the image", sanitize(question))
    return _WS.sub(" ", q).rstrip("?").strip()


def answer_kind(answer: str) -> str:
    """yesno | count | color | other, for a short answer such as "no", "2", "two", "light blue"."""
    tokens = normalize_answer(answer).split()
    if not tokens:
        return "other"
    if tokens[0] in ("yes", "no") and len(tokens) <= 2:
        return "yesno"
    if len(tokens) <= 2 and any(tok.isdigit() or tok in NUMBER_WORDS for tok in tokens):
        return "count"
    if all(tok in COLOR_WORDS or tok in ("light", "dark", "and") for tok in tokens):
        return "color"
    return "other"


def mentions_kind(text: str, kind: str) -> bool:
    """Does ``text`` state an attribute of this kind at all (a color word, a number)?

    A caption that never mentions a color cannot contradict a color answer, and
    one that does not mention an object says nothing about the object's absence.
    """
    tokens = set(normalize_answer(text).split())
    if kind == "color":
        return bool(tokens & COLOR_WORDS)
    if kind == "count":
        return bool(tokens & NUMBER_WORDS) or any(tok.isdigit() for tok in tokens)
    return kind == "other"


def make_claim(question: str, answer: str) -> str:
    """Turn a (question, short answer) pair into a hypothesis an NLI model can judge.

    Full sentences are kept; short phrases such as "red" or "2" are wrapped. The
    "in the photo with ..." clause that identifies the photo becomes "in the image".
    """
    answer = sanitize(answer)
    if len(answer.split()) >= 5 and answer.endswith((".", "!")):
        return answer
    q = core_question(question)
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
