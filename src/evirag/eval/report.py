"""Build the no_rag / retrieval_only / full_rag comparison from saved summaries.

Usage (Colab):
    python -m evirag.eval.report --split test

Reads ``<home>/results/summary_<split>_<mode>.json`` and writes
``comparison_<split>.md`` and ``comparison_<split>.csv`` next to them. Every
number comes from those files; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from evirag.config import add_config_arguments, config_from_args
from evirag.schemas import MODES

MODE_LABELS = {
    "no_rag": "no-RAG (Suy đoán từ kiến thức mô hình)",
    "retrieval_only": "retrieval-only (CLIP + caption top-1)",
    "full_rag": "full grounded RAG (Dựa trên bằng chứng)",
}


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def rows_for(summaries: list[dict[str, Any]], ks: list[int] | None = None) -> tuple[list[str], list[list[Any]]]:
    ks = ks or sorted({int(k.split("@")[1]) for s in summaries for k in s.get("retrieval", {})
                       if k.startswith("clip_recall@")}) or [1, 5, 10]
    header = (
        ["mode", "n", "unverified"]
        + [f"R@{k} CLIP" for k in ks] + [f"R@{k} rerank" for k in ks]
        + ["EM", "token F1", "lenient acc", "answer rate", "false abstain",
           "cite P", "cite R", "grounded", "abstain acc", "abstain P", "abstain R", "abstain F1",
           "p50 total ms", "p95 total ms", "GPU peak MiB", "RAM max MiB", "GPU"]
    )
    rows = []
    for s in summaries:
        ret, ans, abst = s.get("retrieval", {}), s["answer"], s["abstention"]
        total = s["latency_ms"].get("total", {})
        rows.append(
            [MODE_LABELS.get(s["mode"], s["mode"]), s["n_questions"], s["n_unverified"]]
            + [ret.get(f"clip_recall@{k}") for k in ks] + [ret.get(f"rerank_recall@{k}") for k in ks]
            + [ans["exact_match"], ans["token_f1"], ans["lenient_accuracy"], s["answer_rate"],
               s["false_abstention_rate"], s["citation"]["precision"], s["citation"]["recall"],
               s["groundedness"]["rate"], abst["accuracy"], abst["precision"], abst["recall"], abst["f1"],
               total.get("p50"), total.get("p95"),
               s.get("memory", {}).get("gpu_peak_allocated_mib_max"), s.get("memory", {}).get("ram_rss_mib_max"),
               s.get("gpu")]
        )
    return header, rows


def format_table(summaries: list[dict[str, Any]]) -> str:
    header, rows = rows_for(summaries)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def load_summaries(results_dir: Path, split: str) -> list[dict[str, Any]]:
    out = []
    for mode in MODES:
        path = results_dir / f"summary_{split}_{mode}.json"
        if path.exists():
            out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def build_report(results_dir: Path, split: str) -> tuple[Path, Path]:
    summaries = load_summaries(results_dir, split)
    if not summaries:
        raise FileNotFoundError(f"no summary_{split}_*.json in {results_dir}; run evirag.eval.run_eval first")
    header, rows = rows_for(summaries)
    csv_path = results_dir / f"comparison_{split}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)

    notes = []
    for s in summaries:
        flags = []
        if s["n_unverified"]:
            flags.append(f"{s['n_unverified']} câu chưa được người kiểm tra (kết quả SƠ BỘ)")
        if not s.get("complete", True):
            flags.append("chưa chạy hết bộ câu hỏi")
        reasons = ", ".join(f"{k}: {v}" for k, v in s.get("abstain_reasons", {}).items()) or "–"
        notes.append(f"- `{s['mode']}` · signature `{s['signature']}` · lý do từ chối: {reasons}"
                     + (f" · ⚠ {'; '.join(flags)}" if flags else ""))
    md = [
        f"# So sánh 3 chế độ trên tập `{split}`",
        "",
        "Sinh tự động bởi `python -m evirag.eval.report` từ các file `summary_*.json`.",
        "",
        format_table(summaries),
        "",
        "## Ghi chú",
        *notes,
        "",
        "## Định nghĩa",
        "- **R@K CLIP / rerank**: có ít nhất 1 ảnh gold trong Top-K, trước và sau BLIP-ITM rerank "
        "(chỉ full_rag ghi thứ hạng).",
        "- **EM / token F1 / lenient acc**: trên câu có đáp án; từ chối tính 0. Lenient = mọi token của "
        "một đáp án gold xuất hiện trong câu trả lời.",
        "- **answer rate**: tỷ lệ câu được trả lời; **false abstain**: tỷ lệ câu có đáp án bị từ chối.",
        "- **cite P / R**: ID ảnh được trích dẫn so với `gold_image_ids` (câu có đáp án được trả lời).",
        "- **grounded**: tỷ lệ câu trả lời mà bằng chứng được trích dẫn entail (NLI ≥ ngưỡng). "
        "Bổ sung bằng chấm tay ở `grounding_manual_<split>.csv`.",
        "- **abstain**: lớp dương là *từ chối*; so `should_abstain` với kết quả.",
        "- **latency**: p50 / p95 của toàn bộ câu hỏi (ms), sau các lượt warm-up.",
        "- **GPU peak MiB**: đỉnh bộ nhớ tensor CUDA đã cấp phát trong lượt chạy chế độ đó (reset đầu mỗi chế độ; "
        "các model đã nạp của chế độ trước vẫn còn trong bộ nhớ). **RAM max MiB**: RSS lớn nhất của tiến trình.",
    ]
    md_path = results_dir / f"comparison_{split}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path, csv_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args(argv)
    md, csv_path = build_report(config_from_args(args).paths.results_dir, args.split)
    print(md.read_text(encoding="utf-8"))
    print("csv:", csv_path)


if __name__ == "__main__":
    main()
