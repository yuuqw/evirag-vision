"""Evaluation metrics. Pure functions over eval records, no models.

A *record* is one (question, mode) run as written by ``run_eval``::

    {"qid", "mode", "result": RAGResult.to_dict(), "trace": {...},
     "grounded_prob": float | None}

Definitions (also printed in the report):
  Recall@K          >= 1 gold image in the top-K, CLIP order and after rerank (full_rag trace)
  EM / F1           normalised exact match / token F1 vs gold answers, answerable questions,
                    an abstention counts as 0
  lenient           every token of some gold answer appears in the prediction
  citation P / R    cited image IDs vs gold_image_ids, answered answerable questions
  groundedness      share of answers whose claim the cited evidence entails (NLI prob >= tau)
  abstention        positive class = "abstain"; accuracy, precision, recall, F1 over all questions
  latency           p50 / p95 per step in ms (warm-up queries are run before timing)
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from collections.abc import Iterable
from typing import Any

from evirag.schemas import EvalQuestion

_CITES = re.compile(r"\[?\s*IMG-\d+\s*\]?", re.IGNORECASE)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation})
_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ALIASES = {"grey": "gray"}


def normalize(text: str) -> str:
    text = _CITES.sub(" ", text or "").lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    tokens = [_ALIASES.get(_NUMBERS.get(t, t), _NUMBERS.get(t, t)) for t in text.split()]
    return " ".join(tokens)


def exact_match(pred: str, golds: Iterable[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def token_f1(pred: str, golds: Iterable[str]) -> float:
    p = normalize(pred).split()
    best = 0.0
    for g in golds:
        gt = normalize(g).split()
        common = Counter(p) & Counter(gt)
        same = sum(common.values())
        if not p or not gt or same == 0:
            continue
        precision, recall = same / len(p), same / len(gt)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def lenient_match(pred: str, golds: Iterable[str]) -> float:
    p = set(normalize(pred).split())
    return float(any(normalize(g) and set(normalize(g).split()) <= p for g in golds))


def recall_at_k(ranking: list[str], gold: Iterable[str], k: int) -> float:
    return float(bool(set(ranking[:k]) & set(gold)))


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (same as numpy's default), q in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def cited_image_ids(result: dict[str, Any]) -> list[str]:
    by_cite = {ev["cite_id"]: ev["image_id"] for ev in result["evidence"]}
    return [by_cite[c] for c in result["citations"] if c in by_cite]


def abstention_scores(pairs: list[tuple[bool, bool]]) -> dict[str, float | None]:
    """pairs = (should_abstain, abstained). Positive class = abstain."""
    tp = sum(1 for s, a in pairs if s and a)
    fp = sum(1 for s, a in pairs if not s and a)
    fn = sum(1 for s, a in pairs if s and not a)
    tn = sum(1 for s, a in pairs if not s and not a)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    return {
        "accuracy": round((tp + tn) / len(pairs), 4) if pairs else None,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def summarize(
    records: list[dict[str, Any]],
    questions: list[EvalQuestion],
    ks: list[int],
    grounded_threshold: float,
) -> dict[str, Any]:
    by_qid = {q.qid: q for q in questions}
    records = [r for r in records if r["qid"] in by_qid]
    answerable = [r for r in records if not by_qid[r["qid"]].should_abstain]

    def answered(r):
        return r["result"]["status"] == "answered"

    # answer quality (abstaining on an answerable question scores 0)
    em, f1, lenient, lenient_answered = [], [], [], []
    for r in answerable:
        golds = by_qid[r["qid"]].gold_answers
        pred = r["result"]["answer"] if answered(r) else ""
        em.append(exact_match(pred, golds))
        f1.append(token_f1(pred, golds))
        lenient.append(lenient_match(pred, golds))
        if answered(r):
            lenient_answered.append(lenient[-1])

    # retrieval (only modes whose trace carries rankings)
    retrieval: dict[str, float | None] = {}
    with_gold = [r for r in records if by_qid[r["qid"]].gold_image_ids and "clip_ranking" in r.get("trace", {})]
    for k in ks:
        retrieval[f"clip_recall@{k}"] = _mean(
            [recall_at_k(r["trace"]["clip_ranking"], by_qid[r["qid"]].gold_image_ids, k) for r in with_gold])
        retrieval[f"rerank_recall@{k}"] = _mean([
            recall_at_k([c["image_id"] for c in r["trace"].get("candidates", [])], by_qid[r["qid"]].gold_image_ids, k)
            for r in with_gold
        ])

    # citations (answered answerable questions that cite something)
    cite_p, cite_r = [], []
    for r in answerable:
        cited = set(cited_image_ids(r["result"]))
        gold = set(by_qid[r["qid"]].gold_image_ids)
        if answered(r) and cited and gold:
            cite_p.append(len(cited & gold) / len(cited))
            cite_r.append(len(cited & gold) / len(gold))

    # groundedness (answered records that have evidence)
    grounded = [
        float(r["grounded_prob"] >= grounded_threshold)
        for r in records
        if answered(r) and r.get("grounded_prob") is not None
    ]

    # latency
    steps: dict[str, list[float]] = {}
    for r in records:
        for step, ms in r["result"]["latency_ms"].items():
            steps.setdefault(step, []).append(ms)
    latency = {
        step: {"p50": round(percentile(v, 50), 2), "p95": round(percentile(v, 95), 2), "n": len(v)}
        for step, v in sorted(steps.items())
    }

    abst = abstention_scores([(by_qid[r["qid"]].should_abstain, not answered(r)) for r in records])

    # per question type: how often each type is answered / answered correctly / refused, and why
    by_type: dict[str, dict[str, Any]] = {}
    for qtype in sorted({by_qid[r["qid"]].type for r in records}):
        rs = [r for r in records if by_qid[r["qid"]].type == qtype]
        correct = [lenient_match(r["result"]["answer"], by_qid[r["qid"]].gold_answers)
                   for r in rs if answered(r) and by_qid[r["qid"]].gold_answers]
        by_type[qtype] = {
            "n": len(rs),
            "answer_rate": _mean([float(answered(r)) for r in rs]),
            "correct_rate": round(sum(correct) / len(rs), 4) if rs and not by_qid[rs[0]["qid"]].should_abstain
            else None,
            "abstain_reasons": dict(Counter(r["result"]["abstain_reason"] for r in rs if not answered(r))),
        }
    n_answerable = len(answerable)
    return {
        "n_questions": len(records),
        "n_answerable": n_answerable,
        "n_unverified": sum(1 for r in records if not by_qid[r["qid"]].verified_by_human),
        "answer": {
            "exact_match": _mean(em),
            "token_f1": _mean(f1),
            "lenient_accuracy": _mean(lenient),
            "lenient_accuracy_when_answered": _mean(lenient_answered),
        },
        "answer_rate": _mean([float(answered(r)) for r in records]),
        "false_abstention_rate": _mean([float(not answered(r)) for r in answerable]),
        "retrieval": retrieval,
        "citation": {"precision": _mean(cite_p), "recall": _mean(cite_r), "n": len(cite_p)},
        "groundedness": {"rate": _mean(grounded), "n": len(grounded), "threshold": grounded_threshold},
        "abstention": abst,
        "abstain_reasons": dict(Counter(r["result"]["abstain_reason"] for r in records if not answered(r))),
        "by_type": by_type,
        "latency_ms": latency,
    }
