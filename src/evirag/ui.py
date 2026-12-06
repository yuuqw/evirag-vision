"""Gradio demo UI.

The gallery shows exactly the cited images, in citation order. Every answer
comes with the evidence table, per-step latency, the pipeline trace (route,
candidates, gate decisions, prompt, raw generation) and the model registry
state (which models are loaded, load time, RAM/GPU before and after).

Errors never crash the app: invalid input and model load failures are shown as
a message (with the model name for a load failure) and the trace says what
failed. One inference runs at a time (``concurrency_limit=1`` on every event
that touches the models), shared by the button and the Enter key.
"""

from __future__ import annotations

import html
import json
import logging
import time
from typing import Any

from evirag.evidence.table import TABLE_COLUMNS, evidence_rows
from evirag.generation.abstain import ABSTAIN_MESSAGES
from evirag.pipeline import MODE_MODELS, EviRAGPipeline, PipelineOutput
from evirag.registry import ModelLoadError, memory_snapshot

log = logging.getLogger(__name__)

MODE_LABELS = {
    "full_rag": "Dựa trên bằng chứng",
    "retrieval_only": "Chỉ truy hồi (caption ảnh top-1)",
    "no_rag": "Suy đoán từ kiến thức mô hình",
}
MODE_CHOICES = [(label, mode) for mode, label in MODE_LABELS.items()]

EXAMPLES = [
    "What color is the double-decker bus?",
    "How many giraffes are standing near the tree?",
    "What is the man holding while surfing?",
    "What is the name of the pilot's dog?",
]

MODEL_COLUMNS = ["model", "model_id", "trạng thái", "số lần nạp", "nạp (s)", "RAM trước→sau (MiB)",
                 "GPU trước→sau (MiB)", "lỗi"]

# Trace keys shown in the UI, in this order (the rest of the trace is kept as well).
TRACE_ORDER = ("route", "question", "abstained_at", "nonvisual_kind", "gate1_signal", "gate1_score", "max_itm", "vqa_question", "vqa_cache_hits",
               "gate2", "citation", "raw_answer", "answer_filled_from_citation", "context", "candidates", "clip_ranking", "prompt")


def render_answer(out: PipelineOutput) -> str:
    r = out.result
    label = MODE_LABELS[r.mode]
    total = r.latency_ms.get("total")
    timing = f" · {total:.0f} ms" if total is not None else ""
    if r.status == "abstained":
        msg = ABSTAIN_MESSAGES.get(r.abstain_reason or "", "Từ chối trả lời.")
        gate = out.trace.get("abstained_at")
        where = f" (tại `{gate}`)" if gate else ""
        return (f"### ⛔ Từ chối trả lời\n**Lý do:** `{r.abstain_reason}`{where}: {html.escape(msg)}"
                f"\n\n_Nhãn: {label}{timing}_")
    method = f" · gắn citation: `{r.citation_method}`" if r.citation_method else ""
    return f"### {html.escape(r.answer)}\n\n_Nhãn: **{label}**{method}{timing}_"


def render_error(message: str) -> str:
    return f"### ⚠️ Lỗi\n{html.escape(message)}"


def gallery_items(pipe: EviRAGPipeline, out: PipelineOutput) -> list[tuple[Any, str]]:
    """Cited images when answered; the considered candidates when abstained."""
    r = out.result
    by_cite = {ev.cite_id: ev for ev in r.evidence}
    shown = [by_cite[c] for c in r.citations] if r.citations else r.evidence
    images = pipe.c.images.load_many([ev.image_id for ev in shown])
    # retrieval_only never runs the reranker, so only the CLIP score is meaningful there.
    score = (lambda ev: f"CLIP {ev.clip_score:.2f}") if r.mode == "retrieval_only" else (
        lambda ev: f"ITM {ev.itm_score:.2f}"
    )
    return [(img, f"[{ev.cite_id}] {ev.image_id} · {score(ev)} · {ev.caption}") for img, ev in zip(images, shown)]


def _arrow(a: Any, b: Any) -> str:
    return "–" if a is None and b is None else f"{a} → {b}"


def model_rows(pipe: EviRAGPipeline) -> list[list[Any]]:
    if pipe.registry is None:
        return []
    return [
        [s["name"], s["model_id"], s["status"], s["load_count"], s["load_seconds"],
         _arrow(s["ram_before_mib"], s["ram_after_mib"]), _arrow(s["gpu_before_mib"], s["gpu_after_mib"]),
         s["error"] or ""]
        for s in pipe.registry.status()
    ]


def system_status(pipe: EviRAGPipeline) -> dict[str, Any]:
    cfg = pipe.cfg
    return {
        "device": pipe.registry.device if pipe.registry else "n/a",
        "memory_mib": memory_snapshot(),
        "thresholds": {"tau_retrieval": cfg.gates.tau_retrieval, "nli_entailment_min": cfg.gates.nli_entailment_min,
                       "contradiction_min": cfg.gates.contradiction_min, "min_itm": cfg.evidence.min_itm},
        "switches": {"use_text_rerank": cfg.retrieval.use_text_rerank, "use_ocr": cfg.evidence.use_ocr,
                     "use_contradiction": cfg.gates.use_contradiction},
        "vqa_cache_entries": len(getattr(pipe, "_vqa_cache", {})),
    }


def build_trace(pipe: EviRAGPipeline, out: PipelineOutput, mode: str) -> dict[str, Any]:
    r = out.result
    trace: dict[str, Any] = {
        "route": {"mode": mode, "status": r.status, "abstain_reason": r.abstain_reason,
                  "citations": r.citations, "citation_method": r.citation_method,
                  "models_used": [n for n in MODE_MODELS[mode] if pipe.registry is None or n in pipe.registry.names()]},
        "latency_ms": r.latency_ms,
    }
    for key in TRACE_ORDER:
        if key in out.trace:
            trace[key] = out.trace[key]
    for key, value in out.trace.items():
        trace.setdefault(key, value)
    return json.loads(json.dumps(trace, default=str))  # JSON-safe for gr.JSON


def answer_fn(pipe: EviRAGPipeline):
    """Returns (answer, gallery, evidence table, latency, trace, model table, system status)."""

    def _fn(question: str, mode: str):
        empty: tuple = ([], [], "{}")
        question = (question or "").strip()
        if not question:
            return (render_error("Hãy nhập câu hỏi (tiếng Anh)."), *empty, {"error": "empty_question"},
                    model_rows(pipe), system_status(pipe))
        t0 = time.perf_counter()
        try:
            out = pipe.run(question, mode)
            gallery = gallery_items(pipe, out)
        except ValueError as exc:  # invalid input (too long, unknown mode ...)
            return (render_error(f"Câu hỏi không hợp lệ: {exc}"), *empty, {"error": "invalid_input", "detail": str(exc)},
                    model_rows(pipe), system_status(pipe))
        except ModelLoadError as exc:
            log.exception("model load failed")
            return (render_error(f"Không nạp được model `{exc.name}`: {exc.cause}"), *empty,
                    {"error": "model_load_failed", "model": exc.name, "detail": str(exc.cause)},
                    model_rows(pipe), system_status(pipe))
        except Exception as exc:  # pragma: no cover - last resort, keep the app alive
            log.exception("pipeline failed")
            ms = round((time.perf_counter() - t0) * 1000, 2)
            return (render_error(f"Lỗi khi xử lý: {type(exc).__name__}: {exc}"), *empty,
                    {"error": "pipeline_failed", "type": type(exc).__name__, "detail": str(exc), "elapsed_ms": ms},
                    model_rows(pipe), system_status(pipe))
        latency = json.dumps(out.result.latency_ms, indent=2)
        return (render_answer(out), gallery, evidence_rows(out.result.evidence), latency,
                build_trace(pipe, out, mode), model_rows(pipe), system_status(pipe))

    return _fn


def preload_fn(pipe: EviRAGPipeline):
    def _fn(mode: str):
        try:
            pipe.preload([mode])
            msg = f"Đã nạp các model của chế độ `{mode}`."
        except ModelLoadError as exc:
            msg = f"⚠️ Không nạp được model `{exc.name}`: {exc.cause}"
        return msg, model_rows(pipe), system_status(pipe)

    return _fn


def unload_fn(pipe: EviRAGPipeline):
    def _fn():
        names = pipe.registry.unload_all() if pipe.registry else []
        pipe.clear_caches()
        msg = f"Đã giải phóng: {', '.join(names)}." if names else "Không có model nào đang nạp."
        return msg, model_rows(pipe), system_status(pipe)

    return _fn


def build_demo(pipe: EviRAGPipeline):
    import gradio as gr

    max_chars = pipe.cfg.runtime.max_question_chars
    with gr.Blocks(title="EviRAG-Vision") as demo:
        gr.Markdown(
            "# EviRAG-Vision\nHỏi bằng **tiếng Anh** về kho ảnh COCO + TextVQA. Câu trả lời có citation `[IMG-xx]` "
            "khớp với ảnh trong gallery; hệ thống từ chối khi bằng chứng không đủ. Model được nạp khi cần lần đầu "
            "(lazy loading); xem tab *Model & bộ nhớ*."
        )
        with gr.Row():
            question = gr.Textbox(label=f"Câu hỏi (tối đa {max_chars} ký tự)", placeholder="What color is the bus?",
                                  max_length=max_chars, scale=4)
            mode = gr.Radio(MODE_CHOICES, value="full_rag", label="Chế độ", scale=2)
        ask = gr.Button("Hỏi", variant="primary")
        answer = gr.Markdown()
        gallery = gr.Gallery(label="Ảnh được trích dẫn", columns=5, height="auto")
        with gr.Tab("Bằng chứng"):
            table = gr.Dataframe(headers=TABLE_COLUMNS, label="Bảng bằng chứng", wrap=True)
            latency = gr.Code(label="Độ trễ từng bước (ms)", language="json")
        with gr.Tab("Trace"):
            trace = gr.JSON(label="Trace của lượt hỏi (route, ứng viên, gate, prompt, câu trả lời thô)")
        with gr.Tab("Model & bộ nhớ"):
            with gr.Row():
                preload = gr.Button("Nạp trước model của chế độ đang chọn")
                unload = gr.Button("Giải phóng tất cả model")
            status_msg = gr.Markdown()
            models = gr.Dataframe(headers=MODEL_COLUMNS, value=model_rows(pipe), label="Model registry", wrap=True)
            system = gr.JSON(value=system_status(pipe), label="Thiết bị, bộ nhớ, ngưỡng")
        gr.Examples(EXAMPLES, inputs=question)

        outputs = [answer, gallery, table, latency, trace, models, system]
        # One inference at a time, shared by click and Enter (concurrency_id), so two
        # requests never load the same model or touch the VQA cache together.
        for event in (ask.click, question.submit):
            event(answer_fn(pipe), inputs=[question, mode], outputs=outputs,
                  concurrency_limit=1, concurrency_id="inference")
        preload.click(preload_fn(pipe), inputs=[mode], outputs=[status_msg, models, system],
                      concurrency_limit=1, concurrency_id="inference")
        unload.click(unload_fn(pipe), outputs=[status_msg, models, system],
                     concurrency_limit=1, concurrency_id="inference")
    demo.queue(default_concurrency_limit=1)
    return demo
