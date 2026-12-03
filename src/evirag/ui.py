"""Gradio demo UI. The gallery shows exactly the cited images, in citation order."""

from __future__ import annotations

import html
import json
from typing import Any

from evirag.evidence.table import TABLE_COLUMNS, evidence_rows
from evirag.generation.abstain import ABSTAIN_MESSAGES
from evirag.pipeline import EviRAGPipeline, PipelineOutput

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


def render_answer(out: PipelineOutput) -> str:
    r = out.result
    label = MODE_LABELS[r.mode]
    if r.status == "abstained":
        msg = ABSTAIN_MESSAGES.get(r.abstain_reason or "", "Từ chối trả lời.")
        return f"### ⛔ Từ chối trả lời\n**Lý do:** `{r.abstain_reason}`: {html.escape(msg)}\n\n_Nhãn: {label}_"
    method = f" · gắn citation: `{r.citation_method}`" if r.citation_method else ""
    return f"### {html.escape(r.answer)}\n\n_Nhãn: **{label}**{method}_"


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


def answer_fn(pipe: EviRAGPipeline):
    def _fn(question: str, mode: str):
        if not question or not question.strip():
            return "Hãy nhập câu hỏi (tiếng Anh).", [], [], "{}"
        out = pipe.run(question, mode)
        latency = json.dumps(out.result.latency_ms, indent=2)
        return render_answer(out), gallery_items(pipe, out), evidence_rows(out.result.evidence), latency

    return _fn


def build_demo(pipe: EviRAGPipeline):
    import gradio as gr

    with gr.Blocks(title="EviRAG-Vision") as demo:
        gr.Markdown(
            "# EviRAG-Vision\nHỏi bằng **tiếng Anh** về ~1.200 ảnh COCO. Câu trả lời có citation `[IMG-xx]` "
            "khớp với ảnh trong gallery; hệ thống từ chối khi bằng chứng không đủ."
        )
        with gr.Row():
            question = gr.Textbox(label="Câu hỏi", placeholder="What color is the bus?", scale=4)
            mode = gr.Radio(MODE_CHOICES, value="full_rag", label="Chế độ", scale=2)
        ask = gr.Button("Hỏi", variant="primary")
        answer = gr.Markdown()
        gallery = gr.Gallery(label="Ảnh được trích dẫn", columns=5, height="auto")
        table = gr.Dataframe(headers=TABLE_COLUMNS, label="Bảng bằng chứng", wrap=True)
        latency = gr.Code(label="Độ trễ (ms)", language="json")
        gr.Examples(EXAMPLES, inputs=question)

        outputs = [answer, gallery, table, latency]
        ask.click(answer_fn(pipe), inputs=[question, mode], outputs=outputs)
        question.submit(answer_fn(pipe), inputs=[question, mode], outputs=outputs)
    return demo
