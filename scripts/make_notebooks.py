"""Generate the Colab notebooks in notebooks/ from the cell lists below.

    python scripts/make_notebooks.py

Notebooks only install, call functions from ``evirag`` and display results.
Edit this file (not the .ipynb) so the shared setup cell stays identical.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP_MD = """## 0. Cài đặt (chạy lại mỗi phiên Colab mới)
- Runtime → Change runtime type → **T4 GPU**, runtime version **2026.10** (không để *latest*).
- Code lấy từ **một** trong hai nguồn:
  - **A. File zip trên Drive** (mặc định): chạy `python scripts/pack_for_colab.py` trên máy, tải `dist/evirag-vision.zip` lên `MyDrive/evirag/evirag-vision.zip`.
  - **B. GitHub**: điền `GITHUB_URL`.
- Không cài lại `torch`/`numpy` có sẵn trên Colab."""

SETUP_CODE = """import os, sys
EVIRAG_HOME = "/content/drive/MyDrive/evirag"          # artifact lưu bền trên Drive
CODE_ZIP    = f"{EVIRAG_HOME}/evirag-vision.zip"       # nguồn A
GITHUB_URL  = ""                                       # nguồn B, vd "https://github.com/<USER>/evirag-vision.git"
REPO        = "/content/evirag-vision"

os.environ["EVIRAG_HOME"] = EVIRAG_HOME
os.environ["EVIRAG_LOCAL_DATA"] = "/content/data"      # ảnh giải nén ở đĩa local (đọc nhanh)
os.environ["HF_HOME"] = "/content/hf_cache"            # cache model, đặt trước khi import transformers

from google.colab import drive
drive.mount("/content/drive")

if GITHUB_URL:
    if os.path.isdir(f"{REPO}/.git"):
        !git -C {REPO} pull -q
    else:
        !git clone -q {GITHUB_URL} {REPO}
else:
    assert os.path.exists(CODE_ZIP), f"Chưa có {CODE_ZIP}: hãy tải file zip code lên Drive"
    !rm -rf {REPO} && mkdir -p {REPO} && unzip -q -o "{CODE_ZIP}" -d {REPO}

%cd {REPO}
!pip install -q -r requirements.txt
!pip install -q -e . --no-deps
sys.path.insert(0, f"{REPO}/src")   # import được ngay, không cần restart kernel

import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KHÔNG CÓ GPU")"""

CONFIG_CODE = """from evirag.config import load_config
cfg = load_config("configs/default.yaml")   # ghi đè thử: load_config(..., overrides=["gates.tau_retrieval=0.4"])
print(cfg.paths.home_dir, "|", cfg.paths.local_data_dir)"""


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


NB01 = [
    md("""# 01 · Dữ liệu
Tải COCO val2017, chọn 1.200 ảnh (`seed=42`), ghi metadata kèm license và URL theo từng ảnh.
Kết quả trên Drive: `evirag/data/{metadata.jsonl, images_selected.zip, coco_reference_captions.jsonl, selection.json}`, `evirag/results/data_stats.json`.

Chạy lại an toàn: tải tiếp phần dở, bỏ qua ảnh đã giải nén."""),
    md(SETUP_MD),
    code(SETUP_CODE),
    code(CONFIG_CODE),
    md("""## 1. Tải dữ liệu (~1 GB, vào đĩa local `/content/data/raw`)"""),
    code("""from evirag.data.download import download_all
paths = download_all(cfg)
for k, p in paths.items():
    print(k, p, f"{p.stat().st_size/1e6:.0f} MB")"""),
    md("""## 2. Chọn ảnh, giải nén, ghi metadata
Caption COCO do người viết được ghi riêng vào `coco_reference_captions.jsonl`, **chỉ dùng để đánh giá**."""),
    code("""import json
from evirag.data.prepare import run_prepare
stats = run_prepare(cfg)
print(json.dumps({k: v for k, v in stats.items() if k != "by_license"}, indent=2))
print("\\nLicense:")
for name, n in stats["by_license"].items():
    print(f"  {n:>5}  {name}")"""),
    md("""## 3. Xem thử vài ảnh"""),
    code("""import matplotlib.pyplot as plt
from evirag.data.store import ImageStore, load_metadata
records = load_metadata(cfg)
store = ImageStore(cfg.paths.local_data_dir, records)
ids = list(records)[:6]
fig, axes = plt.subplots(1, 6, figsize=(20, 4))
for ax, i in zip(axes, ids):
    ax.imshow(store.load(i)); ax.set_title(i, fontsize=8); ax.axis("off")
plt.show()
print(records[ids[0]])"""),
    md("""## 4. Dọn đĩa (tùy chọn)
`val2017.zip` không cần nữa sau khi đã có `images_selected.zip` trên Drive."""),
    code("""# !rm -f /content/data/raw/val2017.zip"""),
]

NB02 = [
    md("""# 02 · Caption + CLIP index
1. BLIP sinh caption cho từng ảnh (resume được: `evirag/cache/captions_blip.jsonl`).
2. CLIP ViT-B/32 embedding → FAISS `IndexFlatIP` (vector chuẩn hóa L2) → `evirag/index/`.

Cần chạy notebook 01 trước."""),
    md(SETUP_MD),
    code(SETUP_CODE),
    code(CONFIG_CODE),
    code("""from evirag.data.store import ensure_local_data
ensure_local_data(cfg)   # phiên mới: giải nén images_selected.zip từ Drive về /content/data"""),
    md("""## 1. Caption bằng BLIP
Nếu phiên bị ngắt, chạy lại ô này: các ảnh đã có caption sẽ được bỏ qua."""),
    code("""import gc, torch
from evirag.evidence.caption import BlipCaptioner, run_captioning
captioner = BlipCaptioner.from_config(cfg)
n_new = run_captioning(cfg, captioner=captioner)
print("caption mới:", n_new)
del captioner; gc.collect(); torch.cuda.empty_cache()"""),
    code("""from evirag.data.store import load_metadata
records = load_metadata(cfg)
missing = [i for i, r in records.items() if not r.caption]
print(len(records), "ảnh,", len(missing), "ảnh chưa có caption")
for i in list(records)[:5]:
    print(i, "→", records[i].caption)"""),
    md("""## 2. CLIP embedding + FAISS index"""),
    code("""from evirag.retrieval.clip_index import ClipEncoder, build_index
encoder = ClipEncoder.from_config(cfg)
index = build_index(cfg, encoder=encoder)
print("index:", index.index.ntotal, "vector")
!ls -la {cfg.paths.index_dir}"""),
    md("""## 3. Thử truy vấn Top-N"""),
    code("""import matplotlib.pyplot as plt
from evirag.data.store import ImageStore
from evirag.retrieval.clip_index import ClipRetriever
retriever = ClipRetriever.from_config(cfg, encoder=encoder)
store = ImageStore(cfg.paths.local_data_dir, records)

def show(query, k=5):
    hits = retriever.search(query, k)
    fig, axes = plt.subplots(1, k, figsize=(4 * k, 4))
    for ax, (i, s) in zip(axes, hits):
        ax.imshow(store.load(i)); ax.set_title(f"{s:.3f}\\n{records[i].caption[:40]}", fontsize=8); ax.axis("off")
    plt.suptitle(query); plt.show()
    for rank, (i, s) in enumerate(hits, 1):
        print(f"{rank}. {s:.4f}  {i}  {records[i].caption}")

show("a double decker bus on a city street")"""),
    code("""show("a person riding a surfboard")"""),
    md("""## 4. Lưu môi trường đã chạy được
Sau lần chạy thành công đầu tiên: tải file này về và đặt vào repo `requirements-colab.lock.txt`."""),
    code("""!pip freeze > {EVIRAG_HOME}/requirements-colab.lock.txt
print("đã lưu", f"{EVIRAG_HOME}/requirements-colab.lock.txt")"""),
]

NB03 = [
    md("""# 03 · Demo end-to-end
CLIP Top-20 → BLIP-ITM rerank Top-5 → Gate 1 → VQA → bảng bằng chứng → Gate 2 → FLAN-T5 → Gate 3 (citation + NLI).

Cần chạy 01 và 02 trước. Ngưỡng trong `configs/default.yaml` hiện là **giá trị tạm**, sẽ chọn lại trên tập dev (M5)."""),
    md(SETUP_MD),
    code(SETUP_CODE),
    code(CONFIG_CODE),
    code("""from evirag.data.store import ensure_local_data
ensure_local_data(cfg)"""),
    md("""## 1. Nạp toàn bộ model (một lần)"""),
    code("""from evirag.pipeline import EviRAGPipeline
pipe = EviRAGPipeline.from_config(cfg)
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv"""),
    md("""## 2. Hỏi và xem bằng chứng"""),
    code("""import json
import matplotlib.pyplot as plt
from evirag.evidence.table import format_table

def ask(question, mode="full_rag", show_prompt=False):
    out = pipe.run(question, mode)
    r = out.result
    print("Q:", question, f"[{mode}]")
    if r.status == "answered":
        print("A:", r.answer, "| citations:", r.citations, "| method:", r.citation_method)
    else:
        print("ABSTAIN:", r.abstain_reason, "| tại:", out.trace.get("abstained_at"))
    if r.evidence:
        print(format_table(r.evidence))
        shown = [e for e in r.evidence if e.cite_id in r.citations] or r.evidence
        fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 4), squeeze=False)
        for ax, e in zip(axes[0], shown):
            ax.imshow(pipe.c.images.load_many([e.image_id])[0])
            ax.set_title(f"[{e.cite_id}] ITM {e.itm_score:.2f}\\n{e.vqa_answer}", fontsize=9); ax.axis("off")
        plt.show()
    if show_prompt and "prompt" in out.trace:
        print(out.trace["prompt"])
    print("latency (ms):", r.latency_ms)
    return out

_ = ask("What color is the double decker bus?", show_prompt=True)"""),
    code("""_ = ask("What is the name of the pilot's dog?")   # mong đợi: từ chối"""),
    code("""for mode in ("no_rag", "retrieval_only", "full_rag"):
    _ = ask("What is the man holding while surfing?", mode=mode)
    print("=" * 80)"""),
    md("""## 3. Gradio
`share=True` tạo link **công khai, tạm thời**: chỉ bật khi demo, tắt bằng nút Stop của ô."""),
    code("""from evirag.ui import build_demo
demo = build_demo(pipe)
demo.launch(share=True, debug=True)"""),
]


def main() -> None:
    out_dir = ROOT / "notebooks"
    out_dir.mkdir(exist_ok=True)
    for name, cells in (("01_data.ipynb", NB01), ("02_index.ipynb", NB02), ("03_demo.ipynb", NB03)):
        path = out_dir / name
        path.write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
