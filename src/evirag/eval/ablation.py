"""Bonus ablations: what each extension changes, measured with the SAME models.

Usage (Colab, after thresholds are fixed in configs/default.yaml):
    python -m evirag.eval.ablation --config configs/default.yaml

Runs (one config switch at a time, nothing is tuned here):

  test split, full_rag, normal retrieval
    full            the final system (all switches on)
    no_text_rerank  retrieval.use_text_rerank=false  -> BLIP-ITM order only
    no_gate2        gates.use_contradiction=false    -> contradiction check off
    no_gate0        gates.use_nonvisual=false        -> non-visual question check off

  ocr split (TextVQA reading questions, gold image given = oracle retrieval)
    ocr_on          the final system
    ocr_off         evidence.use_ocr=false

Writes ``results/ablation.md`` / ``ablation.csv`` (+ the per-variant
``summary_*__<tag>.json`` and raw records). Every number is read back from those
files. Gate 2 before/after also lists, question by question, what happened to
the answers Gate 2 blocked.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

from evirag.config import Config, add_config_arguments, load_config
from evirag.eval.metrics import lenient_match
from evirag.eval.questions import load_questions, questions_path
from evirag.jsonl import read_jsonl

log = logging.getLogger(__name__)

TEST_VARIANTS = {
    "full": [],
    "no_text_rerank": ["retrieval.use_text_rerank=false"],
    "no_gate2": ["gates.use_contradiction=false"],
    "no_gate0": ["gates.use_nonvisual=false"],
}
OCR_VARIANTS = {
    "ocr_on": [],
    "ocr_off": ["evidence.use_ocr=false"],
}
LABELS = {
    "full": "full RAG (mọi phần mở rộng bật)",
    "no_text_rerank": "bỏ cross-encoder text rerank",
    "no_gate2": "bỏ Gate 2 (kiểm tra mâu thuẫn)",
    "no_gate0": "bỏ Gate 0 (câu hỏi không nhìn thấy được)",
    "ocr_on": "có OCR (ảnh gold cho sẵn)",
    "ocr_off": "không OCR (ảnh gold cho sẵn)",
}
COLUMNS = ["split", "variant", "n", "R@1 rerank", "R@5 rerank", "lenient acc", "lenient acc (answered)",
           "answer rate", "false abstain", "abstain acc", "abstain F1", "cite P", "grounded",
           "contradiction abstains", "p50 total ms"]


def run_ablations(cfg_path: str | None, base_overrides: list[str] | None = None, pipeline=None,
                  limit: int | None = None, split: str = "test") -> tuple[Path, Path]:
    from evirag.eval.run_eval import run_eval
    from evirag.pipeline import EviRAGPipeline

    base_overrides = list(base_overrides or [])
    base = load_config(cfg_path, overrides=base_overrides)
    if pipeline is None:
        pipeline = EviRAGPipeline.from_config(base)
    if base.retrieval.use_text_rerank and pipeline.c.text_reranker is None:
        raise ValueError("the pipeline has no text reranker loaded but the config enables it")

    for tag, extra in TEST_VARIANTS.items():
        cfg = load_config(cfg_path, overrides=base_overrides + extra)
        run_eval(cfg, split, ["full_rag"], pipeline=pipeline, limit=limit, tag=tag)
    if questions_path(base, "ocr").exists():
        for tag, extra in OCR_VARIANTS.items():
            cfg = load_config(cfg_path, overrides=base_overrides + extra)
            run_eval(cfg, "ocr", ["full_rag"], pipeline=pipeline, limit=limit, oracle=True, tag=tag)
    else:
        log.warning("no questions_ocr.jsonl (TextVQA not prepared?): OCR on/off skipped")
    return build_ablation_report(base, split)


# --------------------------------------------------------------------------- report


def _load(results_dir: Path, split: str, tag: str) -> dict[str, Any] | None:
    path = results_dir / f"summary_{split}_full_rag__{tag}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _row(split: str, tag: str, s: dict[str, Any]) -> list[Any]:
    ret, ans, abst = s.get("retrieval", {}), s["answer"], s["abstention"]
    return [split, LABELS.get(tag, tag), s["n_questions"], ret.get("rerank_recall@1"), ret.get("rerank_recall@5"),
            ans["lenient_accuracy"], ans.get("lenient_accuracy_when_answered"), s["answer_rate"],
            s["false_abstention_rate"], abst["accuracy"], abst["f1"], s["citation"]["precision"],
            s["groundedness"]["rate"], s.get("abstain_reasons", {}).get("contradiction", 0),
            s["latency_ms"].get("total", {}).get("p50")]


def gate2_effect(on_raw: Path, off_raw: Path, questions_file: Path) -> dict[str, Any]:
    """Questions Gate 2 blocked (on) and what the system answered without it (off)."""
    questions = {q.qid: q for q in load_questions(questions_file)}
    on = {r["qid"]: r for r in read_jsonl(on_raw)}
    off = {r["qid"]: r for r in read_jsonl(off_raw)}
    blocked = [qid for qid, r in on.items() if r["result"]["abstain_reason"] == "contradiction"]
    rows, counts = [], {"blocked": len(blocked), "off_correct": 0, "off_wrong": 0, "off_abstained": 0,
                        "should_abstain": 0}
    for qid in blocked:
        q, r = questions[qid], off.get(qid)
        if r is None:
            continue
        res = r["result"]
        counts["should_abstain"] += q.should_abstain
        if res["status"] != "answered":
            outcome = "abstained"
        elif q.gold_answers and lenient_match(res["answer"], q.gold_answers):
            outcome = "correct"
        else:
            outcome = "wrong"
        counts[f"off_{outcome}"] += 1
        probs = on[qid]["trace"].get("gate2", {}).get("contradicted", {})
        rows.append({"qid": qid, "type": q.type, "question": q.question, "gold": q.gold_answers,
                     "answer_without_gate2": res["answer"], "outcome_without_gate2": outcome,
                     "contradicted": probs})
    return {"counts": counts, "questions": rows}


def build_ablation_report(cfg: Config, split: str = "test") -> tuple[Path, Path]:
    results = cfg.paths.results_dir
    rows, found = [], {}
    for sp, variants in ((split, TEST_VARIANTS), ("ocr", OCR_VARIANTS)):
        for tag in variants:
            s = _load(results, sp, tag)
            if s is not None:
                found[(sp, tag)] = s
                rows.append(_row(sp, tag, s))
    if not rows:
        raise FileNotFoundError(f"no ablation summaries in {results}; run evirag.eval.ablation first")

    csv_path = results / "ablation.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        writer.writerows(rows)

    def fmt(v: Any) -> str:
        return "–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)

    md = ["# Ablation các phần mở rộng (bonus)", "",
          "Sinh tự động bởi `python -m evirag.eval.ablation` từ `summary_*__<variant>.json`. "
          "Mỗi dòng chỉ đổi **một** công tắc so với `full`; cùng model, cùng ngưỡng (đã chốt trên dev).", "",
          "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    md += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]

    effect = None
    if (split, "full") in found and (split, "no_gate2") in found:
        effect = gate2_effect(Path(found[(split, "full")]["raw_records"]),
                              Path(found[(split, "no_gate2")]["raw_records"]),
                              Path(found[(split, "full")]["questions_file"]))
        (results / "gate2_effect.json").write_text(json.dumps(effect, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
        c = effect["counts"]
        md += ["", "## Gate 2 trước / sau", "",
               f"- Gate 2 chặn **{c['blocked']}** câu ở cấu hình `full` "
               f"({c['should_abstain']} trong số đó là câu lẽ ra phải từ chối).",
               f"- Khi tắt Gate 2, các câu đó: đúng {c['off_correct']}, sai {c['off_wrong']}, "
               f"vẫn bị từ chối ở gate khác {c['off_abstained']}.",
               "- Chi tiết từng câu: `gate2_effect.json`. Gate 2 có ích khi số câu *sai* lớn hơn số câu *đúng*."]
    if (split, "full") in found and (split, "no_gate0") in found:
        md += ["", "## Gate 0 trước / sau (theo loại câu)", "",
               "Gate 0 từ chối câu hỏi về thông tin ảnh không thể có (tên, tuổi, số điện thoại, chủ sở hữu, "
               "nơi/ngày chụp) trước khi chạy mô hình. Câu *không có đáp án* của bộ test được sinh từ chính các "
               "loại thông tin này, nên tỷ lệ từ chối của loại câu đó khi bật Gate 0 là **lạc quan**.", "",
               "| loại câu | n | answer rate (full) | answer rate (bỏ Gate 0) | đúng (full) | đúng (bỏ Gate 0) "
               "| lý do từ chối (full) |", "|---|---|---|---|---|---|---|"]
        on_t, off_t = found[(split, "full")].get("by_type", {}), found[(split, "no_gate0")].get("by_type", {})
        for qtype in sorted(set(on_t) | set(off_t)):
            a, b = on_t.get(qtype, {}), off_t.get(qtype, {})
            md.append(f"| {qtype} | {a.get('n', b.get('n'))} | {fmt(a.get('answer_rate'))} | "
                      f"{fmt(b.get('answer_rate'))} | {fmt(a.get('correct_rate'))} | {fmt(b.get('correct_rate'))} | "
                      f"{a.get('abstain_reasons', {})} |")
    unverified = sum(s["n_unverified"] for s in found.values())
    md += ["", "## Ghi chú",
           "- `ocr_*`: câu hỏi đọc chữ của TextVQA (đáp án do 10 người gán, lấy đáp án ≥ 3/10). Các câu này "
           "không chỉ rõ ảnh nào nên chạy với **ảnh gold cho sẵn**; chúng đo phần *đọc*, không đo retrieval.",
           "- Trọng số text rerank (`retrieval.text_rerank_weight`) cố định từ trước, không chỉnh theo bảng này.",
           f"- Câu chưa được người kiểm tra trong các lần chạy: {unverified}"
           + (" (kết quả SƠ BỘ)" if unverified else "") + "."]
    md_path = results / "ablation.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path, csv_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--limit", type=int, help="at most N new questions per variant (smoke test)")
    parser.add_argument("--report-only", action="store_true", help="rebuild ablation.md from saved summaries")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.report_only:
        md, _ = build_ablation_report(load_config(args.config, overrides=args.overrides))
    else:
        md, _ = run_ablations(args.config, args.overrides, limit=args.limit)
    print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
