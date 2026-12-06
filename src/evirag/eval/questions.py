"""Draft the dev/test question sets from COCO annotations of the selected images.

Usage (Colab, after data preparation):
    python -m evirag.eval.questions --config configs/default.yaml [--force]

Every draft has ``verified_by_human=false``: a person can look at the image and
accept, fix or reject it (``evirag.eval.review_ui``), or ``auto_review`` accepts
the drafts as generated (gold from COCO annotations, tagged ``[auto-approved]``).

How a question pins down ONE image among ~1.2k: it names a clearly visible
object plus one or two other visible objects such that this combination of
COCO categories occurs in exactly one selected image ("... in the photo with
the giraffe and the car"). Gold answers come from annotations that
are never shown to the system:
  * count   - number of instances of a clearly visible category (COCO instances)
  * yes/no  - whether another category is present
  * color   - the color most human reference captions give the object
Unanswerable questions ask about the same unique images for facts no photo can
show (names, ages, plates, places). Distractors ask about things that are not in
the knowledge base, or about two objects that never appear together.

Outputs (Drive, ``<home>/eval``): questions_{dev,test}.jsonl and
questions_{dev,test}_reserve.jsonl (replacements used by the review UI).
"""

from __future__ import annotations

import argparse
import itertools
import logging
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evirag.config import Config, add_config_arguments, config_from_args
from evirag.jsonl import read_jsonl, write_jsonl
from evirag.schemas import EvalQuestion

log = logging.getLogger(__name__)

TYPES = ("answerable", "unanswerable", "distractor")
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
MAX_COUNT = 4
MIN_AREA_FRAC = 0.005  # objects under 0.5% of the image are too small to count or judge reliably
RESERVE_PER_TYPE = 10

COLORS = ("red", "blue", "green", "yellow", "white", "black", "brown", "orange", "pink", "purple",
          "gray", "grey", "silver")
COLOR_ALIASES = {"grey": "gray"}

ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
PLATED_VEHICLES = {"car", "truck", "bus", "motorcycle"}

_IRREGULAR = {
    "person": "people", "mouse": "mice", "sheep": "sheep", "skis": "pairs of skis",
    "scissors": "pairs of scissors", "knife": "knives", "wine glass": "wine glasses",
}

# Concepts outside COCO's 80 categories; used only if no reference caption mentions them.
ABSENT_CONCEPTS = (
    "penguin", "kangaroo", "camel", "lion", "tiger", "dolphin", "whale", "volcano", "astronaut",
    "submarine", "tractor", "lighthouse", "snowman", "castle", "rocket", "helicopter", "crocodile",
    "monkey", "owl", "peacock", "windmill", "canoe", "piano", "violin", "pyramid",
)
DISTRACTOR_TEMPLATES = (
    "What color is the {c} in the picture?",
    "How many {cs} are in the photo?",
    "What is the {c} doing in the image?",
)
# No "How old ..." questions: an apparent age can be guessed from the pixels, so the
# reference answer "abstain" is debatable. Every template asks for a fact no photo shows.
UNANSWERABLE_TEMPLATES = {
    "person": ("What is the name of the person in the photo with {ctx}?",
               "What is the phone number of the person in the photo with {ctx}?"),
    "animal": ("What is the name of the {a} in the photo with {ctx}?",
               "What is the name of the owner of the {a} in the photo with {ctx}?"),
    "vehicle": ("What is the license plate number of the {a} in the photo with {ctx}?",),
    "any": ("In which city was the photo with {ids} taken?",
            "On what date was the photo with {ids} taken?"),
}


# --------------------------------------------------------------------------- helpers


def plural(name: str) -> str:
    if name in _IRREGULAR:
        return _IRREGULAR[name]
    if name.endswith(("s", "sh", "ch", "x")):
        return name + "es"
    return name + "s"


def article(word: str) -> str:
    return "an" if word[:1] in "aeiou" else "a"


def phrase(categories: tuple[str, ...] | list[str]) -> str:
    """("dog",) -> "the dog"; ("dog", "car") -> "the dog and the car"; 3 -> "the a, the b and the c"."""
    items = [f"the {c}" for c in categories]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


@dataclass
class ImageInfo:
    image_id: str
    counts: Counter = field(default_factory=Counter)
    present: set[str] = field(default_factory=set)  # any labelled instance
    visible: set[str] = field(default_factory=set)  # at least one non-crowd instance >= VISIBLE_FRAC
    clear: set[str] = field(default_factory=set)  # every instance non-crowd and >= MIN_AREA_FRAC


VISIBLE_FRAC = 0.002


def image_infos(rows: list[dict[str, Any]]) -> dict[str, ImageInfo]:
    infos = {}
    for row in rows:
        info = ImageInfo(row["image_id"])
        img_area = float(row["width"]) * float(row["height"])
        unclear: set[str] = set()
        for obj in row["objects"]:
            cat = obj["category"]
            info.present.add(cat)
            info.counts[cat] += 1
            if obj["iscrowd"] or obj["area"] < MIN_AREA_FRAC * img_area:
                unclear.add(cat)
            if not obj["iscrowd"] and obj["area"] >= VISIBLE_FRAC * img_area:
                info.visible.add(cat)
        info.clear = info.present - unclear
        infos[row["image_id"]] = info
    return infos


@dataclass(frozen=True)
class Identifier:
    """``target`` is clearly visible; ``target`` + ``context`` occur together only in this image."""

    image_id: str
    target: str
    context: tuple[str, ...]

    @property
    def objects(self) -> tuple[str, ...]:
        return (self.target, *self.context)


def unique_identifiers(infos: dict[str, ImageInfo], max_context: int = 2) -> dict[str, list[Identifier]]:
    """For each image, every clear target with the smallest visible context that pins the image down.

    Uniqueness is checked against ALL labelled objects (``present``) of every image,
    so no other image contains the same combination.
    """
    where: dict[str, set[str]] = defaultdict(set)
    for info in infos.values():
        for cat in info.present:
            where[cat].add(info.image_id)
    out: dict[str, list[Identifier]] = {}
    for image_id in sorted(infos):
        info = infos[image_id]
        found = []
        for target in sorted(info.clear):
            others = sorted(info.visible - {target}, key=lambda c: (c not in info.clear, c))
            ctx = None
            for size in range(1, max_context + 1):
                for combo in itertools.combinations(others, size):
                    if set.intersection(where[target], *(where[c] for c in combo)) == {image_id}:
                        ctx = combo
                        break
                if ctx:
                    break
            if ctx:
                found.append(Identifier(image_id, target, ctx))
        if found:
            out[image_id] = found
    return out


def _candidate(kind: str, question: str, gold: list[str], image_id: str | None, notes: str) -> dict[str, Any]:
    return {
        "type": "answerable" if kind in ("count", "yesno", "color") else kind,
        "subtype": kind,
        "question": question,
        "gold_answers": gold,
        "gold_image_ids": [image_id] if image_id else [],
        "should_abstain": kind in ("unanswerable", "distractor"),
        "image_id": image_id,
        "notes": notes,
    }


# --------------------------------------------------------------------------- generators


def count_candidates(infos, idents: dict[str, list[Identifier]]) -> list[dict]:
    out = []
    for image_id, items in sorted(idents.items()):
        for ident in items:
            n = infos[image_id].counts[ident.target]
            if 1 <= n <= MAX_COUNT:
                q = f"How many {plural(ident.target)} are in the photo with {phrase(ident.context)}?"
                out.append(_candidate("count", q, [str(n), NUM_WORDS[n]], image_id,
                                      f"count: {n} '{ident.target}' instance(s) in COCO annotations"))
    return out


def yesno_candidates(infos, idents, all_categories: list[str], rng: random.Random) -> list[dict]:
    out = []
    for image_id, items in sorted(idents.items()):
        info = infos[image_id]
        ident = items[0]
        ids = ident.objects
        extra = sorted(info.clear - set(ids))
        if extra:
            c = extra[0]
            q = f"Is there {article(c)} {c} in the photo with {phrase(ids)}?"
            out.append(_candidate("yesno", q, ["yes"], image_id, f"yes/no: '{c}' is labelled in the image"))
        absent = [c for c in all_categories if c not in info.present]
        if absent:
            c = rng.choice(absent)
            q = f"Is there {article(c)} {c} in the photo with {phrase(ids)}?"
            out.append(_candidate("yesno", q, ["no"], image_id, f"yes/no: no '{c}' labelled in the image"))
    return out


def caption_colors(captions: list[str], category: str) -> Counter:
    """How many captions give each color to ``category`` (color within 3 words before it)."""
    head = category.split()[-1]
    votes: Counter = Counter()
    for caption in captions:
        tokens = re.findall(r"[a-z]+", caption.lower())
        found = set()
        for i, tok in enumerate(tokens):
            if tok not in COLORS:
                continue
            for nxt in tokens[i + 1 : i + 4]:
                if nxt in COLORS:
                    break
                if nxt in (head, head + "s", head + "es"):
                    found.add(COLOR_ALIASES.get(tok, tok))
                    break
        votes.update(found)
    return votes


def color_candidates(infos, idents, captions: dict[str, list[str]]) -> list[dict]:
    """Color agreed by >= 2 reference captions and by a strict majority of those that give one."""
    out = []
    for image_id, items in sorted(idents.items()):
        caps = captions.get(image_id, [])
        for ident in items:
            if ident.target == "person":
                continue
            votes = caption_colors(caps, ident.target)
            if not votes:
                continue
            color, n = votes.most_common(1)[0]
            if n >= 2 and n > sum(votes.values()) - n:
                gold = [color] + (["grey"] if color == "gray" else [])
                q = f"What color is the {ident.target} in the photo with {phrase(ident.context)}?"
                out.append(_candidate("color", q, gold, image_id,
                                      f"color: {n}/{len(caps)} reference captions say '{color} {ident.target}'"))
    return out


def unanswerable_candidates(infos, idents) -> list[dict]:
    out = []
    for k, (image_id, items) in enumerate(sorted(idents.items())):
        q = None
        for ident in items:
            group = ("person" if ident.target == "person" else "animal" if ident.target in ANIMALS
                     else "vehicle" if ident.target in PLATED_VEHICLES else None)
            if group:
                templates = UNANSWERABLE_TEMPLATES[group]
                q = templates[k % len(templates)].format(a=ident.target, ctx=phrase(ident.context))
                break
        if q is None:
            q = UNANSWERABLE_TEMPLATES["any"][k % 2].format(ids=phrase(items[0].objects))
        out.append(_candidate("unanswerable", q, [], image_id,
                              f"unanswerable: photo exists ({image_id}) but cannot show this fact"))
    return out


def distractor_candidates(infos, captions: dict[str, list[str]], rng: random.Random) -> list[dict]:
    corpus = " ".join(c.lower() for caps in captions.values() for c in caps)
    out = []
    for k, concept in enumerate(ABSENT_CONCEPTS):
        if re.search(rf"\b{concept}s?\b", corpus):
            continue  # actually present somewhere in the knowledge base
        q = DISTRACTOR_TEMPLATES[k % len(DISTRACTOR_TEMPLATES)].format(c=concept, cs=plural(concept))
        out.append(_candidate("distractor", q, [], None, f"distractor: no '{concept}' in any reference caption"))

    # Two common categories that never appear in the same image.
    freq = Counter(cat for info in infos.values() for cat in info.clear)
    common = sorted(cat for cat, n in freq.items() if n >= 3)
    together = {pair for info in infos.values() for pair in itertools.combinations(sorted(info.present), 2)}
    never = [pair for pair in itertools.combinations(common, 2) if pair not in together]
    rng.shuffle(never)
    for a, c in never[:40]:
        q = f"How many {plural(a)} are next to the {c}?"
        out.append(_candidate("distractor", q, [], None,
                              f"distractor: '{a}' and '{c}' never appear in the same image"))
    return out


# --------------------------------------------------------------------------- assembly


def _round_robin(groups: list[list[dict]]) -> list[dict]:
    out = []
    for items in itertools.zip_longest(*groups):
        out.extend(x for x in items if x is not None)
    return out


def build_question_sets(
    instance_rows: list[dict[str, Any]],
    captions: dict[str, list[str]],
    dev_counts: list[int],
    test_counts: list[int],
    seed: int,
) -> dict[str, list[EvalQuestion]]:
    """Return {"dev", "test", "dev_reserve", "test_reserve"} question lists.

    No image is used by two questions, so dev and test never share an image.
    """
    rng = random.Random(seed)
    infos = image_infos(instance_rows)
    idents = unique_identifiers(infos)
    categories = sorted({c for info in infos.values() for c in info.present})

    def shuffled(items):
        items = list(items)
        rng.shuffle(items)
        return items

    pools = {
        "answerable": _round_robin([
            shuffled(count_candidates(infos, idents)),
            shuffled(yesno_candidates(infos, idents, categories, rng)),
            shuffled(color_candidates(infos, idents, captions)),
        ]),
        "unanswerable": shuffled(unanswerable_candidates(infos, idents)),
        "distractor": shuffled(distractor_candidates(infos, captions, rng)),
    }
    used_images: set[str] = set()
    used_text: set[str] = set()

    def take(kind: str, n: int) -> list[dict]:
        picked = []
        pool = pools[kind]
        while pool and len(picked) < n:
            cand = pool.pop(0)
            if cand["question"] in used_text or (cand["image_id"] and cand["image_id"] in used_images):
                continue
            picked.append(cand)
            used_text.add(cand["question"])
            if cand["image_id"]:
                used_images.add(cand["image_id"])
        return picked

    result: dict[str, list[EvalQuestion]] = {}
    for split, counts, prefix in (("dev", dev_counts, "D"), ("test", test_counts, "T")):
        chosen: list[dict] = []
        for kind, n in zip(TYPES, counts):
            got = take(kind, n)
            if len(got) < n:
                raise ValueError(f"{split}: only {len(got)} '{kind}' candidates available, need {n}")
            chosen.extend(got)
        result[split] = [_to_question(f"{prefix}{k:03d}", c) for k, c in enumerate(chosen, 1)]
    for split, prefix in (("dev", "DR"), ("test", "TR")):
        reserve = [c for kind in TYPES for c in take(kind, RESERVE_PER_TYPE)]
        result[f"{split}_reserve"] = [_to_question(f"{prefix}{k:03d}", c) for k, c in enumerate(reserve, 1)]
    return result


def _to_question(qid: str, cand: dict[str, Any]) -> EvalQuestion:
    return EvalQuestion(
        qid=qid,
        type=cand["type"],
        question=cand["question"],
        gold_answers=cand["gold_answers"],
        gold_image_ids=cand["gold_image_ids"],
        should_abstain=cand["should_abstain"],
        verified_by_human=False,
        notes=f"[draft:{cand['subtype']}] {cand['notes']}",
    )


# --------------------------------------------------------------------------- automatic review

AUTO_APPROVED_TAG = "[auto-approved]"
_AGE = re.compile(r"\bhow old\b", re.IGNORECASE)
_AGE_TEMPLATE = re.compile(r"^How old is the (?P<a>.+?) in the photo with (?P<ctx>.+)\?$", re.IGNORECASE)


def is_age_question(q: EvalQuestion) -> bool:
    return bool(_AGE.search(q.question))


def is_auto_approved(q: EvalQuestion) -> bool:
    return q.verified_by_human and AUTO_APPROVED_TAG in q.notes


def rewrite_age_question(text: str) -> str | None:
    """Same image, same object, a fact no photo shows (None if the text is not an age template)."""
    m = _AGE_TEMPLATE.match(text.strip())
    if not m:
        return None
    a, ctx = m.group("a"), m.group("ctx")
    template = UNANSWERABLE_TEMPLATES["person"][1] if a == "person" else UNANSWERABLE_TEMPLATES["animal"][1]
    return template.format(a=a, ctx=ctx)


def _replace_age(questions: list[EvalQuestion], reserve: list[EvalQuestion]) -> int:
    """Rewrite (or swap for a reserve draft) every "how old" question in place. Returns the count."""
    n = 0
    for k, q in enumerate(questions):
        if not is_age_question(q):
            continue
        new_text = rewrite_age_question(q.question)
        if new_text is not None:
            questions[k] = EvalQuestion.from_dict({
                **q.to_dict(), "question": new_text, "verified_by_human": False,
                "notes": f"{q.notes} | replaces 'how old' draft: {q.question}",
            })
        else:
            swap = next((j for j, r in enumerate(reserve) if r.type == q.type and not is_age_question(r)), None)
            if swap is None:
                log.warning("%s: no reserve question left to replace %r", q.qid, q.question)
                continue
            r = reserve.pop(swap)
            questions[k] = EvalQuestion.from_dict({
                **r.to_dict(), "qid": q.qid, "verified_by_human": False,
                "notes": f"{r.notes} | replaces 'how old' draft: {q.question}",
            })
        n += 1
    return n


def auto_review(cfg: Config, split: str) -> dict[str, int]:
    """Review ``split`` without a person: replace "how old" questions, accept every draft.

    Accepted drafts get ``verified_by_human=true`` with ``[auto-approved]`` in the
    notes, so reports can tell them apart from questions a person checked. Human
    decisions already in the file are kept. The files are only rewritten when
    something changed, so evaluation signatures stay stable across re-runs.
    """
    path, reserve_path = questions_path(cfg, split), questions_path(cfg, f"{split}_reserve")
    questions = load_questions(path)
    reserve = load_questions(reserve_path) if reserve_path.exists() else []
    reserve_age = 0
    for k, r in enumerate(reserve):  # keep the reserve free of age questions too
        new_text = rewrite_age_question(r.question) if is_age_question(r) else None
        if new_text is not None:
            reserve[k] = EvalQuestion.from_dict({**r.to_dict(), "question": new_text,
                                                 "notes": f"{r.notes} | replaces 'how old' draft: {r.question}"})
            reserve_age += 1
    replaced = _replace_age(questions, reserve)
    approved = 0
    for k, q in enumerate(questions):
        if not q.verified_by_human:
            questions[k] = EvalQuestion.from_dict({
                **q.to_dict(), "verified_by_human": True, "notes": f"{q.notes} {AUTO_APPROVED_TAG}".strip(),
            })
            approved += 1
    if replaced or approved:
        write_jsonl(path, [q.to_dict() for q in questions])
    if reserve_path.exists() and (reserve_age or replaced):
        write_jsonl(reserve_path, [q.to_dict() for q in reserve])
    return {
        "age_replaced": replaced,
        "auto_approved": approved,
        "human_verified": sum(q.verified_by_human and not is_auto_approved(q) for q in questions),
        "total": len(questions),
    }


# --------------------------------------------------------------------------- I/O


def questions_path(cfg: Config, split: str) -> Path:
    return cfg.paths.eval_dir / f"questions_{split}.jsonl"


def load_questions(path: str | Path) -> list[EvalQuestion]:
    questions = [EvalQuestion.from_dict(row) for row in read_jsonl(path, skip_partial_last=False)]
    ids = [q.qid for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate qids in {path}")
    return questions


def load_reference_captions(cfg: Config) -> dict[str, list[str]]:
    from evirag.data.prepare import REFERENCE_CAPTIONS_FILE

    return {row["image_id"]: row["captions"] for row in read_jsonl(cfg.paths.data_dir / REFERENCE_CAPTIONS_FILE)}


def load_instances(cfg: Config) -> list[dict[str, Any]]:
    from evirag.data.download import archive_name, download
    from evirag.data.prepare import INSTANCES_FILE, write_eval_annotations

    path = cfg.paths.data_dir / INSTANCES_FILE
    if not path.exists():
        ann_zip = download(cfg.data.coco_annotations_url,
                           cfg.paths.downloads_dir / archive_name(cfg.data.coco_annotations_url))
        write_eval_annotations(cfg, ann_zip)
    return list(read_jsonl(path))


# --------------------------------------------------------------------------- OCR reading questions (TextVQA)

OCR_MIN_AGREEMENT = 3  # an answer counts as gold when >= 3 of the 10 TextVQA annotators gave it


def _norm_vote(answer: str) -> str:
    return " ".join(str(answer).lower().split())


def ocr_questions(rows: list[dict[str, Any]], n: int, seed: int) -> list[EvalQuestion]:
    """Reading questions about TextVQA images, for the OCR on/off comparison.

    One question per image (lowest question_id with a consensus answer), ``n``
    images sampled with ``seed``. Gold answers are the human TextVQA answers
    given by >= 3 of 10 annotators (the VQA-accuracy convention); questions whose
    majority answer is "unanswerable" are skipped. The answers were written by
    humans, so ``verified_by_human`` is true and the note says where they come from.
    These questions do not identify their image, so they are run with the gold
    image given ("oracle retrieval"): they measure reading, not retrieval.
    """
    by_image: dict[str, tuple[dict[str, Any], list[str], Counter]] = {}
    for row in sorted(rows, key=lambda r: r["question_id"]):
        if row["image_id"] in by_image:
            continue
        votes = Counter(_norm_vote(a) for a in row["answers"] if _norm_vote(a))
        if not votes or votes.most_common(1)[0][0] == "unanswerable":
            continue
        gold = [a for a, k in votes.most_common() if k >= OCR_MIN_AGREEMENT and a != "unanswerable"]
        if gold:
            by_image[row["image_id"]] = (row, gold, votes)
    images = sorted(by_image)
    if len(images) < n:
        log.warning("only %d TextVQA images have a consensus answer (%d requested)", len(images), n)
    picked = sorted(random.Random(seed).sample(images, min(n, len(images))))
    out = []
    for k, image_id in enumerate(picked, 1):
        row, gold, votes = by_image[image_id]
        out.append(EvalQuestion(
            qid=f"O{k:03d}", type="answerable", question=row["question"].strip(), gold_answers=gold,
            gold_image_ids=[image_id], verified_by_human=True,
            notes=f"[textvqa:{row['question_id']}] human answers from TextVQA, "
                  f"top answer given by {votes[gold[0]]}/10 annotators",
        ))
    return out


def generate_ocr_questions(cfg: Config, force: bool = False) -> Path | None:
    """Write ``questions_ocr.jsonl``; None when TextVQA was not prepared."""
    from evirag.data.prepare import TEXTVQA_QUESTIONS_FILE

    src = cfg.paths.data_dir / TEXTVQA_QUESTIONS_FILE
    out = questions_path(cfg, "ocr")
    if not src.exists() or cfg.eval.ocr_count == 0:
        return None
    if out.exists() and not force:
        return out
    write_jsonl(out, [q.to_dict() for q in ocr_questions(list(read_jsonl(src)), cfg.eval.ocr_count,
                                                         cfg.eval.questions_seed)])
    return out


def generate_question_files(cfg: Config, force: bool = False) -> dict[str, Path]:
    for split in ("dev", "test"):
        path = questions_path(cfg, split)
        if path.exists() and not force and any(q.verified_by_human for q in load_questions(path)):
            raise FileExistsError(f"{path} already has human-verified questions; use --force to overwrite")
    sets = build_question_sets(
        load_instances(cfg), load_reference_captions(cfg),
        cfg.eval.dev_counts, cfg.eval.test_counts, cfg.eval.questions_seed,
    )
    out = {}
    for name, questions in sets.items():
        path = questions_path(cfg, name)
        write_jsonl(path, [q.to_dict() for q in questions])
        out[name] = path
    ocr = generate_ocr_questions(cfg, force)
    if ocr is not None:
        out["ocr"] = ocr
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--force", action="store_true", help="overwrite files that contain verified questions")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for name, path in generate_question_files(config_from_args(args), force=args.force).items():
        qs = load_questions(path)
        print(f"{name:<13} {len(qs):>4} questions  {dict(Counter(q.type for q in qs))}  -> {path}")


if __name__ == "__main__":
    main()
