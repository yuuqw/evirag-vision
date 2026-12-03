"""Deterministic stand-ins for the ML models, for CPU-only tests."""

from __future__ import annotations

from evirag.schemas import ImageRecord


def make_records(n: int = 4) -> dict[str, ImageRecord]:
    captions = [
        "a red double decker bus driving down a street",
        "two giraffes standing next to a tree",
        "a man riding a wave on a surfboard",
        "a plate of food with broccoli and rice",
    ]
    out = {}
    for k in range(n):
        image_id = f"coco_{k + 1:012d}"
        out[image_id] = ImageRecord(
            image_id=image_id,
            file=f"images/{image_id}.jpg",
            source_dataset="coco_val2017",
            source_url=f"http://images.cocodataset.org/val2017/{k + 1:012d}.jpg",
            license="Attribution License (http://creativecommons.org/licenses/by/2.0/)",
            width=640,
            height=480,
            caption=captions[k % len(captions)],
        )
    return out


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, text, k):
        return self.hits[:k]


class FakeReranker:
    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def score(self, text, images):
        return [self.scores[i] for i in images]  # FakeImages returns the ids themselves


class FakeVqa:
    def __init__(self, answers: dict[str, str]):
        self.answers = answers
        self.calls = []

    def answer(self, images, questions):
        self.calls.append((list(images), list(questions)))
        return [self.answers.get(i, "") for i in images]


class FakeGenerator:
    def __init__(self, output: str):
        self.output = output
        self.prompts = []

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.output


class FakeNli:
    """Entailment if every word of the claim's answer appears in the premise;
    contradiction for premise/claim pairs registered in ``contradictions``."""

    def __init__(self, contradictions: set[tuple[str, str]] | None = None):
        self.contradictions = contradictions or set()

    def predict(self, pairs):
        out = []
        for premise, claim in pairs:
            if any(a in premise and b in claim for a, b in self.contradictions):
                out.append({"contradiction": 0.95, "entailment": 0.02, "neutral": 0.03})
                continue
            answer = claim.rsplit(" is ", 1)[-1].rstrip(".").lower()
            ok = all(w in premise.lower() for w in answer.split())
            out.append({"contradiction": 0.05, "entailment": 0.9 if ok else 0.1, "neutral": 0.05 if ok else 0.85})
        return out


class FakeImages:
    def load_many(self, ids):
        return list(ids)
