"""Gradio page for the human check of draft questions.

For each question it shows the gold image, the eval-only reference captions and
the draft answer. The reviewer can:
  * Accept      -> verified_by_human = true (gold answers as typed in the box)
  * Reject      -> the question is replaced by the next reserve draft of the same
                   type (same qid, still unverified)
Every action is saved to the Drive file immediately.

Usage (Colab):  see the review section of the notebook, or
    python -m evirag.eval.review_ui --split test --share
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evirag.config import Config, add_config_arguments, config_from_args
from evirag.eval.questions import load_questions, load_reference_captions, questions_path
from evirag.jsonl import write_jsonl
from evirag.schemas import EvalQuestion


class ReviewSession:
    """State + file I/O, kept free of Gradio so it can be unit tested."""

    def __init__(self, path: Path, reserve_path: Path):
        self.path, self.reserve_path = Path(path), Path(reserve_path)
        self.questions = load_questions(self.path)
        self.reserve = load_questions(self.reserve_path) if self.reserve_path.exists() else []

    def save(self) -> None:
        write_jsonl(self.path, [q.to_dict() for q in self.questions])
        write_jsonl(self.reserve_path, [q.to_dict() for q in self.reserve])

    def progress(self) -> str:
        done = sum(q.verified_by_human for q in self.questions)
        return f"{done}/{len(self.questions)} câu đã xác minh · còn {len(self.reserve)} câu dự phòng"

    def next_index(self, start: int = 0) -> int:
        n = len(self.questions)
        for k in range(n):
            idx = (start + k) % n
            if not self.questions[idx].verified_by_human:
                return idx
        return start % n

    def accept(self, idx: int, gold_text: str, note: str = "") -> None:
        q = self.questions[idx]
        golds = [g.strip() for g in gold_text.split("|") if g.strip()] if not q.should_abstain else []
        updated = EvalQuestion.from_dict({
            **q.to_dict(),
            "gold_answers": golds,
            "verified_by_human": True,
            "notes": (q.notes + (f" | reviewer: {note}" if note else "")).strip(),
        })
        self.questions[idx] = updated
        self.save()

    def reject(self, idx: int) -> bool:
        """Replace with the next reserve draft of the same type. False if none is left."""
        q = self.questions[idx]
        for k, cand in enumerate(self.reserve):
            if cand.type == q.type:
                self.reserve.pop(k)
                self.questions[idx] = EvalQuestion.from_dict({
                    **cand.to_dict(), "qid": q.qid,
                    "notes": f"{cand.notes} | replaces rejected draft: {q.question}",
                })
                self.save()
                return True
        return False


def build_review_app(cfg: Config, split: str):
    import gradio as gr

    from evirag.data.store import ImageStore, load_metadata

    session = ReviewSession(questions_path(cfg, split), questions_path(cfg, f"{split}_reserve"))
    store = ImageStore(cfg.paths.local_data_dir, load_metadata(cfg))
    refs = load_reference_captions(cfg)

    def view(idx: int):
        q = session.questions[idx]
        images = [(store.load(i), i) for i in q.gold_image_ids if i in store.records]
        captions = "\n".join(f"- {c}" for i in q.gold_image_ids for c in refs.get(i, [])) or "(không có ảnh gold)"
        status = "✅ đã xác minh" if q.verified_by_human else "⏳ chưa xác minh"
        info = (f"### {q.qid} · `{q.type}` · {status}\n**{q.question}**\n\n"
                f"should_abstain = `{q.should_abstain}`\n\n_{q.notes}_\n\n**Caption người viết (chỉ để kiểm tra):**\n{captions}")
        return idx, info, images, " | ".join(q.gold_answers), session.progress()

    with gr.Blocks(title=f"Review {split}") as app:
        gr.Markdown(
            f"# Kiểm tra câu hỏi `{split}`\nXem ảnh, sửa đáp án (ngăn cách bằng `|`) rồi **Chấp nhận**. "
            "Câu sai hoặc mơ hồ (ví dụ có nhiều ảnh khớp, đáp án không thấy được trong ảnh) thì **Loại**."
        )
        idx = gr.State(session.next_index())
        progress = gr.Markdown()
        info = gr.Markdown()
        gallery = gr.Gallery(label="Ảnh gold", columns=2, height=420)
        gold = gr.Textbox(label="Đáp án gold (ngăn cách bằng |, để trống nếu nên từ chối)")
        note = gr.Textbox(label="Ghi chú (tùy chọn)")
        with gr.Row():
            accept = gr.Button("✓ Chấp nhận", variant="primary")
            reject = gr.Button("✗ Loại, thay bằng câu dự phòng")
            prev_btn = gr.Button("← Trước")
            next_btn = gr.Button("Sau →")
        outputs = [idx, info, gallery, gold, progress]

        def on_accept(i, g, n):
            session.accept(i, g, n)
            return view(session.next_index(i + 1))

        def on_reject(i):
            if not session.reject(i):
                gr.Warning("Hết câu dự phòng cùng loại; hãy sửa câu này hoặc sinh lại bộ câu hỏi.")
            return view(i)

        app.load(lambda i: view(i), inputs=idx, outputs=outputs)
        accept.click(on_accept, inputs=[idx, gold, note], outputs=outputs)
        reject.click(on_reject, inputs=idx, outputs=outputs)
        prev_btn.click(lambda i: view((i - 1) % len(session.questions)), inputs=idx, outputs=outputs)
        next_btn.click(lambda i: view((i + 1) % len(session.questions)), inputs=idx, outputs=outputs)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)
    build_review_app(config_from_args(args), args.split).launch(share=args.share)


if __name__ == "__main__":
    main()
