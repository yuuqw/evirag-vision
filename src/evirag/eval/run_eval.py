"""Run the question sets through no_rag / retrieval_only / full_rag and score them.

Usage (Colab):
    python -m evirag.eval.run_eval --split test --mode all
    python -m evirag.eval.run_eval --split dev --mode full_rag --set gates.tau_retrieval=0.4

Resumable: one JSONL record per (question, mode) is appended to
``<home>/results/raw/<split>/<mode>__<signature>.jsonl``. The signature hashes
the config, the question file and the mode, so a changed threshold or edited
question set starts a fresh file instead of mixing runs.

Writes ``<home>/results/summary_<split>_<mode>.json`` (metrics, GPU, signature,
memory, model load log) and ``grounding_manual_<split>.csv`` (sample for the
manual groundedness check).

Latency protocol: every model the mode uses is preloaded and warmed up first, the
VQA cache is cleared before each question, and CUDA is synchronised around each
question, so a latency is never a model load or a cache hit. Memory: the CUDA
peak is reset at the start of each mode; process RSS and CUDA memory are sampled
after every question (``memory`` in the summary keeps max / last).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from evirag import __version__
from evirag.config import Config, add_config_arguments, config_from_args
from evirag.eval.metrics import cited_image_ids, summarize
from evirag.eval.questions import load_questions, questions_path
from evirag.evidence.text import evidence_premise, make_claim
from evirag.generation.citation import strip_citations
from evirag.jsonl import append_jsonl, read_jsonl
from evirag.schemas import MODES, EvalQuestion, RAGResult

log = logging.getLogger(__name__)

# Trace keys kept in eval records (the full prompt is kept for error analysis).
TRACE_KEYS = ("nonvisual_kind", "oracle_image_ids", "clip_ranking", "candidates", "max_itm", "gate1_signal", "gate1_score", "vqa_question", "gate2", "context",
              "prompt", "raw_answer", "answer_filled_from_citation", "citation", "abstained_at", "vqa_cache_hits")


def eval_signature(cfg: Config, questions_file: Path, mode: str, oracle: bool = False) -> str:
    cfg_dict = cfg.to_dict()
    cfg_dict.pop("paths")  # where files live does not change results
    payload = json.dumps(
        {"config": cfg_dict, "questions": hashlib.sha256(Path(questions_file).read_bytes()).hexdigest(),
         "mode": mode, "oracle": oracle, "version": __version__},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def raw_path(cfg: Config, split: str, mode: str, signature: str) -> Path:
    return cfg.paths.results_dir / "raw" / split / f"{mode}__{signature}.jsonl"


def grounded_probability(nli, question: str, result: RAGResult) -> float | None:
    """NLI entailment of the answer claim given everything the cited evidence says."""
    if result.status != "answered" or not result.citations:
        return None
    by_cite = {ev.cite_id: ev for ev in result.evidence}
    premise = " ".join(evidence_premise(by_cite[c]) for c in result.citations)
    claim = make_claim(question, strip_citations(result.answer))
    return round(nli.predict([(premise, claim)])[0]["entailment"], 4)


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:  # pragma: no cover
        pass


def summarize_memory(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Max and last value of each per-question memory sample (MiB)."""
    samples = [r["memory"] for r in records if r.get("memory")]
    out: dict[str, Any] = {"n_samples": len(samples)}
    for key in ("ram_rss_mib", "gpu_allocated_mib", "gpu_reserved_mib", "gpu_peak_allocated_mib"):
        values = [s[key] for s in samples if s.get(key) is not None]
        out[f"{key}_max"] = max(values) if values else None
        out[f"{key}_last"] = values[-1] if values else None
    return out


def run_mode(pipe, cfg: Config, split: str, mode: str, questions: list[EvalQuestion], qfile: Path,
             limit: int | None = None, oracle: bool = False) -> tuple[Path, list[dict[str, Any]]]:
    """``oracle``: give the pipeline the gold image instead of retrieving (reading-only evaluation)."""
    from evirag.registry import memory_snapshot, reset_peak_memory

    signature = eval_signature(cfg, qfile, mode, oracle)
    path = raw_path(cfg, split, mode, signature)
    done = {r["qid"]: r for r in read_jsonl(path)} if path.exists() else {}
    todo = [q for q in questions if q.qid not in done][: limit if limit is not None else None]
    log.info("%s/%s: %d done, %d to run -> %s", split, mode, len(done), len(todo), path)

    if todo:
        pipe.preload([mode], extra=["nli"])  # model load time never counts as latency
        reset_peak_memory()
    if todo and cfg.eval.latency_warmup:
        for q in questions[: cfg.eval.latency_warmup]:  # warm-up: results discarded
            pipe.run(q.question, mode, image_ids=q.gold_image_ids if oracle else None)

    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x  # noqa: E731
    for q in tqdm(todo, desc=f"{split}/{mode}"):
        if hasattr(pipe, "clear_caches"):
            pipe.clear_caches()  # no question is timed on a VQA cache hit
        _cuda_sync()
        out = pipe.run(q.question, mode, image_ids=q.gold_image_ids if oracle else None)
        _cuda_sync()
        record = {
            "qid": q.qid,
            "split": split,
            "mode": mode,
            "signature": signature,
            "result": out.result.to_dict(),
            "trace": {k: out.trace[k] for k in TRACE_KEYS if k in out.trace},
            "grounded_prob": grounded_probability(pipe.c.nli, q.question, out.result),
            "memory": memory_snapshot(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        append_jsonl(path, [record])
        done[q.qid] = record
    order = {q.qid: k for k, q in enumerate(questions)}
    return path, sorted(done.values(), key=lambda r: order.get(r["qid"], 1 << 30))


def summary_path(cfg: Config, split: str, mode: str, tag: str | None = None) -> Path:
    return cfg.paths.results_dir / f"summary_{split}_{mode}{f'__{tag}' if tag else ''}.json"


def write_summary(cfg: Config, split: str, mode: str, summary: dict[str, Any], path: Path,
                  tag: str | None = None) -> Path:
    out = summary_path(cfg, split, mode, tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("summary -> %s", out)
    return out


def export_grounding_sample(cfg: Config, split: str, records: list[dict[str, Any]],
                            questions: list[EvalQuestion]) -> Path:
    """CSV of answered full_rag records for the manual groundedness check."""
    by_qid = {q.qid: q for q in questions}
    answered = [r for r in records if r["result"]["status"] == "answered"]
    rng = random.Random(cfg.eval.questions_seed)
    sample = sorted(rng.sample(answered, min(cfg.eval.grounding_manual_sample, len(answered))),
                    key=lambda r: r["qid"])
    out = cfg.paths.results_dir / f"grounding_manual_{split}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "question", "answer", "cited_image_ids", "cited_evidence",
                         "gold_answers", "nli_entailment", "manual_grounded (1/0)", "manual_note"])
        for r in sample:
            res = r["result"]
            by_cite = {ev["cite_id"]: ev for ev in res["evidence"]}
            evidence = " || ".join(
                f"[{c}] caption: {by_cite[c]['caption']} | answer: {by_cite[c]['vqa_answer']}"
                for c in res["citations"] if c in by_cite
            )
            writer.writerow([r["qid"], by_qid[r["qid"]].question, res["answer"],
                             " ".join(cited_image_ids(res)), evidence,
                             " | ".join(by_qid[r["qid"]].gold_answers), r.get("grounded_prob"), "", ""])
    return out


def run_eval(cfg: Config, split: str, modes: list[str], questions_file: Path | None = None,
             pipeline=None, limit: int | None = None, oracle: bool = False,
             tag: str | None = None) -> dict[str, dict[str, Any]]:
    """Run ``modes`` on the ``split`` questions and write one summary per mode.

    ``tag`` names a variant (ablation) so its summary does not overwrite the main
    one: ``summary_<split>_<mode>__<tag>.json``. ``oracle`` (full_rag only) gives
    each question its gold image instead of retrieving.
    """
    from evirag.runtime import gpu_name

    qfile = Path(questions_file) if questions_file else questions_path(cfg, split)
    questions = load_questions(qfile)
    n_unverified = sum(not q.verified_by_human for q in questions)
    if n_unverified:
        log.warning("%d/%d questions are not verified by a human yet: results are PRELIMINARY",
                    n_unverified, len(questions))
    from evirag.pipeline import EviRAGPipeline

    if pipeline is None:
        pipeline = EviRAGPipeline.from_config(cfg)
    elif pipeline.cfg is not cfg:
        # Reuse the loaded models but make sure THIS config's thresholds are applied.
        pipeline = pipeline.with_config(cfg)

    summaries = {}
    for mode in modes:
        if oracle and mode != "full_rag":
            raise ValueError("oracle evaluation only exists for full_rag")
        path, records = run_mode(pipeline, cfg, split, mode, questions, qfile, limit, oracle)
        summary = summarize(records, questions, cfg.eval.recall_ks, cfg.gates.nli_entailment_min)
        summary.update({
            "split": split,
            "mode": mode,
            "signature": records[0]["signature"] if records else eval_signature(cfg, qfile, mode, oracle),
            "tag": tag,
            "oracle_retrieval": oracle,
            "questions_file": str(qfile),
            "raw_records": str(path),
            "gpu": gpu_name(),
            "gates": dict(vars(cfg.gates)),
            "switches": {"use_text_rerank": cfg.retrieval.use_text_rerank, "use_ocr": cfg.evidence.use_ocr,
                         "use_contradiction": cfg.gates.use_contradiction,
                         "use_nonvisual": cfg.gates.use_nonvisual, "gate1_signal": cfg.gates.gate1_signal,
                         "fill_citation_only": cfg.generation.fill_citation_only},
            "evidence_min_itm": cfg.evidence.min_itm,
            "complete": len(records) == len(questions),
            "memory": summarize_memory(records),
            "model_loads": pipeline.registry.status() if getattr(pipeline, "registry", None) else [],
        })
        write_summary(cfg, split, mode, summary, path, tag)
        if mode == "full_rag" and not tag and not oracle:
            export_grounding_sample(cfg, split, records, questions)
        summaries[mode] = summary
    return summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--split", choices=["dev", "test", "ocr"], required=True)
    parser.add_argument("--mode", action="append", choices=[*MODES, "all"], default=[],
                        help="repeatable; default all three")
    parser.add_argument("--questions", help="question file (default <home>/eval/questions_<split>.jsonl)")
    parser.add_argument("--limit", type=int, help="run at most N new questions per mode (smoke test)")
    parser.add_argument("--oracle", action="store_true", help="give the gold image instead of retrieving")
    parser.add_argument("--tag", help="variant name for ablation summaries")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    modes = list(MODES) if not args.mode or "all" in args.mode else args.mode
    if args.oracle and not args.mode:
        modes = ["full_rag"]
    summaries = run_eval(config_from_args(args), args.split, modes, args.questions, limit=args.limit,
                         oracle=args.oracle, tag=args.tag)
    from evirag.eval.report import format_table

    print(format_table(list(summaries.values())))


if __name__ == "__main__":
    main()
