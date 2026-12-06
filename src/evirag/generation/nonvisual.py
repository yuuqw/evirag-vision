"""Gate 0: questions about facts a photo cannot show.

Names, ages, phone numbers or owners of the people and animals in a photo, and
where or when a photo was taken, are not visible in the pixels. A vision model
asked such a question still produces a guess ("max", "555"), and Gate 3 cannot
catch it: the guess is exactly the VQA answer the citation check compares with.
FLAN-T5 does not refuse these either (tried on the first dev runs: it answers
"[IMG-01]" to every question). So the system refuses them up front, before any
model runs. Not guessing who a person is, or how to reach them, is also the
right behaviour for a photo search tool.

The patterns are deliberately narrow so that reading questions stay answerable:
"what is the name of the store?" or "what phone number is on the sign?" ask
for visible text (OCR) and are NOT matched; only names / ages / phone numbers /
owners of people and animals are. License plates are not matched either: a
plate is often readable in the image.

Caveat for the report: the unanswerable test questions are generated from the
same kinds of facts, so the abstention measured on them with this gate on is
optimistic. The ablation ``no_gate0`` measures the system without it.
"""

from __future__ import annotations

import re

from evirag.schemas import ABSTAIN_NOT_VISUAL  # noqa: E402,F401  (re-exported)

_BEING = (r"(?:person|people|man|men|woman|women|boy|girl|child|children|kid|kids|baby|player|players|"
          r"guy|lady|gentleman|rider|skier|surfer|skateboarder|driver|pilot|chef|owner|"
          r"animal|dog|dogs|puppy|cat|cats|kitten|horse|horses|cow|cows|sheep|bird|birds|elephant|elephants|"
          r"bear|bears|zebra|zebras|giraffe|giraffes)")

PATTERNS: dict[str, re.Pattern[str]] = {
    # "What is the name of the dog ...", "What is the dog's name", "What is his name"
    "name": re.compile(
        rf"\bname\s+of\s+(?:the|this|that|a|an)\s+(?:\w+\s+)?{_BEING}\b"
        rf"|\b{_BEING}'s\s+name\b|\b(?:his|her|their)\s+names?\b"
        rf"|\bwho\s+is\s+(?:the|this|that)\s+{_BEING}\b",
        re.IGNORECASE),
    "age": re.compile(rf"\bhow\s+old\b|\bage\s+of\s+(?:the|this|that)\s+(?:\w+\s+)?{_BEING}\b|\b(?:his|her)\s+age\b",
                      re.IGNORECASE),
    "contact": re.compile(
        rf"\b(?:phone|telephone|cell)\s+number\s+of\s+(?:the|this|that)\s+(?:\w+\s+)?{_BEING}\b"
        rf"|\b(?:address|e-?mail)\s+of\s+(?:the|this|that)\s+(?:\w+\s+)?{_BEING}\b"
        rf"|\b(?:his|her|their)\s+(?:phone|telephone)\s+number\b",
        re.IGNORECASE),
    "owner": re.compile(r"\bowner\s+of\b|\bwho\s+owns\b|\bwhose\s+\w+\s+is\b", re.IGNORECASE),
    "when_where_taken": re.compile(
        r"\b(?:when|what\s+(?:date|day|year|time)|on\s+what\s+(?:date|day))\b.*\b(?:taken|shot|captured)\b"
        r"|\b(?:where|in\s+(?:which|what)\s+(?:city|country|town|place))\b.*\b(?:taken|shot|captured)\b",
        re.IGNORECASE),
}


def nonvisual_kind(question: str) -> str | None:
    """Which non-visual fact ``question`` asks for (name, age, contact, owner, when_where_taken), or None."""
    q = " ".join((question or "").split())
    for kind, pattern in PATTERNS.items():
        if pattern.search(q):
            return kind
    return None
