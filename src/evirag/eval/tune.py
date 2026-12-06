"""Choose the abstention thresholds on the DEV split only.

Usage (Colab):
    python -m evirag.eval.tune --config configs/default.yaml

Gate 1 thresholds ``gates.gate1_signal`` (default "clip": best CLIP cosine of the
retrieved images); the tau grid depends on the signal (``TAU_GRIDS``).

1. Runs full_rag once on the dev questions with Gate 1 and the Gate 3 NLI check
   relaxed (``tau_retrieval=0``, ``nli_entailment_min=0``), recording for every
   question the Gate 1 score and the per-sentence entailment / lexical support.
2. Replays both gates offline for every (tau_retrieval, nli_entailment_min) on a
   grid. This replay is exact: Gate 1 runs before everything else, and Gate 3
   only decides whether the already generated answer is kept.
3. Picks the pair with the best overall accuracy (correct answer, or abstention
   when the question should be abstained on); ties go to better answer accuracy,
   then to lower thresholds.

Writes ``<home>/results/tuning_dev.json``. Copy the chosen values into
``configs/default.yaml`` (the notebook prints the lines). The test split is
never used here.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from evirag.config import add_config_arguments, load_config
from evirag.eval.metrics import abstention_scores, lenient_match
from evirag.schemas import EvalQuestion

log = logging.getLogger(__name__)

RELAXED = ["gates.tau_retrieval=0.0", "gates.nli_entailment_min=0.0"]
# Gate 1 grids per signal (0.0 = Gate 1 off). CLIP cosines of text vs image sit around 0.15-0.35.
TAU_GRIDS = {
    "rank": [round(0.05 * k, 2) for k in range(0, 20)],  # 0.00 .. 0.95
    "clip": [0.0] + [round(0.15 + 0.01 * k, 2) for k in range(0, 21)],  # 0, 0.15 .. 0.35
}
TAU_GRID = TAU_GRIDS["rank"]
NLI_GRID = [round(0.1 * k, 1) for k in range(1, 10)]  # 0.1 .. 0.9
TUNING_FILE = "tuning_dev.json"


def simulate(record: dict[str, Any], tau: float, nli_min: float) -> tuple[bool, str]:
    """Return (answered, answer) for a relaxed-run record under the given thresholds."""
    result, trace = record["result"], record.get("trace", {})
    score = trace.get("gate1_score", trace.get("max_itm", 0.0))
    if score is not None and score < tau:  # None: Gate 1 did not apply (oracle run)
        return False, ""
    if result["status"] != "answered":  # gate 2, empty context or INSUFFICIENT_EVIDENCE
        return False, ""
    sentences = trace.get("citation", {}).get("sentences", [])
    supported = bool(sentences) and all(
        any(p >= nli_min for p in s["entailment"].values()) or s["lexical"] for s in sentences
    )
    return supported, result["answer"] if supported else ""


def score_grid(records: list[dict[str, Any]], questions: list[EvalQuestion],
               taus: list[float] | None = None) -> list[dict[str, Any]]:
    by_qid = {q.qid: q for q in questions}
    records = [r for r in records if r["qid"] in by_qid]
    grid = []
    for tau in taus or TAU_GRID:
        for nli_min in NLI_GRID:
            correct, pairs, ans_correct, n_ans = 0, [], 0, 0
            for r in records:
                q = by_qid[r["qid"]]
                answered, answer = simulate(r, tau, nli_min)
                pairs.append((q.should_abstain, not answered))
                if q.should_abstain:
                    correct += not answered
                else:
                    n_ans += 1
                    ok = answered and lenient_match(answer, q.gold_answers) == 1.0
                    ans_correct += ok
                    correct += ok
            grid.append({
                "tau_retrieval": tau,
                "nli_entailment_min": nli_min,
                "overall_accuracy": round(correct / len(records), 4) if records else 0.0,
                "answer_accuracy": round(ans_correct / n_ans, 4) if n_ans else None,
                "answer_rate": round(sum(not a for _, a in pairs) / len(pairs), 4) if pairs else None,
                "abstention_f1": abstention_scores(pairs)["f1"],
            })
    return grid


def choose(grid: list[dict[str, Any]]) -> dict[str, Any]:
    return max(grid, key=lambda g: (g["overall_accuracy"], g["answer_accuracy"] or 0.0,
                                    -g["tau_retrieval"], -g["nli_entailment_min"]))


def tune(cfg_path: str | None, overrides: list[str], pipeline=None) -> dict[str, Any]:
    from evirag.eval.questions import load_questions, questions_path
    from evirag.eval.run_eval import run_eval

    cfg = load_config(cfg_path, overrides=[*overrides, *RELAXED])
    qfile = questions_path(cfg, "dev")
    questions = load_questions(qfile)
    summary = run_eval(cfg, "dev", ["full_rag"], qfile, pipeline=pipeline)["full_rag"]
    from evirag.jsonl import read_jsonl

    records = list(read_jsonl(summary["raw_records"]))
    signal = cfg.gates.gate1_signal
    grid = score_grid(records, questions, TAU_GRIDS[signal])
    best = choose(grid)
    out = {
        "split": "dev",
        "n_questions": len(questions),
        "n_unverified": sum(not q.verified_by_human for q in questions),
        "relaxed_run": summary["raw_records"],
        "gate1_signal": signal,
        "tau_grid": TAU_GRIDS[signal],
        "fixed": {"contradiction_min": cfg.gates.contradiction_min, "evidence_min_itm": cfg.evidence.min_itm},
        "objective": "overall accuracy (lenient answer match or correct abstention); ties: answer accuracy, lower thresholds",
        "chosen": best,
        "grid": grid,
    }
    path = cfg.paths.results_dir / TUNING_FILE
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("tuning -> %s", path)
    return out


def tuned_overrides(results_dir: str | Path, gate1_signal: str = "clip") -> list[str]:
    """``--set`` style overrides from a saved tuning run.

    Empty if there is none, or if it was tuned for another Gate 1 signal (files
    written before ``gate1_signal`` existed were tuned on the rerank score): a
    tau chosen on ITM probabilities means nothing on CLIP cosines.
    """
    path = Path(results_dir) / TUNING_FILE
    if not path.exists():
        return []
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("gate1_signal", "rank") != gate1_signal:
        log.warning("%s was tuned for gate1_signal=%s, not %s: ignored, run tune again",
                    path, saved.get("gate1_signal", "rank"), gate1_signal)
        return []
    chosen = saved["chosen"]
    return [f"gates.tau_retrieval={chosen['tau_retrieval']}",
            f"gates.nli_entailment_min={chosen['nli_entailment_min']}"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = tune(args.config, args.overrides)
    best = out["chosen"]
    print(json.dumps(best, indent=2))
    if out["n_unverified"]:
        print(f"WARNING: {out['n_unverified']} dev questions are not human-verified yet")
    print("\nCopy into configs/default.yaml under `gates:`")
    print(f"  tau_retrieval: {best['tau_retrieval']}")
    print(f"  nli_entailment_min: {best['nli_entailment_min']}")


if __name__ == "__main__":
    main()
