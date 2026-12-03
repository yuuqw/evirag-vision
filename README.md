# EviRAG-Vision

Hệ thống RAG đa phương thức có dẫn chứng: tìm ảnh liên quan trong kho khoảng 1.200 ảnh COCO val2017, trích xuất bằng chứng từ từng ảnh, rồi trả lời kèm citation dạng `[IMG-01]`. Hệ thống từ chối trả lời khi bằng chứng không đủ.

> Trạng thái: code M1–M4 và 3 gate đã xong, **chưa chạy trên Colab**. Xem [docs/PROGRESS.md](docs/PROGRESS.md).

## Kiến trúc

```
Offline:  COCO → chọn 1.200 ảnh (seed 42) → BLIP caption → CLIP embedding → FAISS IndexFlatIP
Online:   câu hỏi → CLIP Top-20 → BLIP-ITM rerank Top-5 → Gate 1 (điểm thấp)
          → VQA có mục tiêu → bảng bằng chứng → Gate 2 (mâu thuẫn trong cùng ảnh)
          → context ≤ 512 token → FLAN-T5 → Gate 3 (citation + NLI) → câu trả lời + gallery
```

## Chạy trên Google Colab

1. **Đóng gói code** (trên máy cá nhân):
   ```powershell
   .\.venv\Scripts\python.exe scripts\pack_for_colab.py
   ```
   Tải `dist/evirag-vision.zip` lên Google Drive tại `MyDrive/evirag/evirag-vision.zip`.
   (Hoặc đẩy lên GitHub rồi điền `GITHUB_URL` trong ô cài đặt của notebook.)
2. **Mở notebook trên Colab** (File → Upload notebook), chọn runtime **T4 GPU**, runtime version **2026.10**:

| Notebook | Việc | Khi nào chạy |
|---|---|---|
| `notebooks/01_data.ipynb` | Tải COCO (~1 GB), chọn ảnh, metadata, zip ảnh lên Drive | chạy một lần |
| `notebooks/02_index.ipynb` | BLIP caption, CLIP + FAISS index | chạy một lần, resume được |
| `notebooks/03_demo.ipynb` | Nạp model, hỏi thử, bảng bằng chứng, Gradio | mỗi lần demo |

Artifact được lưu trên Drive tại `MyDrive/evirag/{data,index,cache,results}`, nên mở phiên mới không phải làm lại các bước trên.

Lệnh tương đương (chạy trong thư mục repo trên Colab):
```bash
python -m evirag.data.download --config configs/default.yaml
python -m evirag.data.prepare  --config configs/default.yaml          # hoặc: ... restore
python -m evirag.evidence.caption --config configs/default.yaml
python -m evirag.retrieval.clip_index build --config configs/default.yaml
python -m evirag.retrieval.clip_index query --config configs/default.yaml --text "a red bus"
python app/gradio_app.py --config configs/default.yaml --share        # link công khai tạm thời
```

## Phát triển trên máy cá nhân (CPU)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pytest -q
```
Test dùng mô hình giả, không tải model. Sau khi sửa `scripts/make_notebooks.py`, chạy lại script này để sinh lại notebook.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/evirag/data/` | Tải, chọn ảnh, metadata, khôi phục ảnh khi mở phiên mới |
| `src/evirag/retrieval/` | CLIP + FAISS, BLIP-ITM rerank |
| `src/evirag/evidence/` | Caption, VQA, NLI, bảng bằng chứng, kiểm tra mâu thuẫn |
| `src/evirag/generation/` | Context builder, FLAN-T5, citation, gate từ chối |
| `src/evirag/pipeline.py` | Pipeline online và 2 baseline (`no_rag`, `retrieval_only`) |
| `src/evirag/ui.py`, `app/` | Giao diện Gradio |
| `configs/default.yaml` | Tên model, ngưỡng, đường dẫn |
| `notebooks/` | Notebook Colab, sinh từ `scripts/make_notebooks.py` |
| `tests/` | Unit test chạy trên CPU |

## Cấu hình

`evirag.config.load_config()` đọc `configs/default.yaml` và kiểm tra kiểu, khoảng giá trị và khóa lạ. Có thể ghi đè từng khóa: `load_config(overrides=["gates.tau_retrieval=0.3"])` hoặc `--set gates.tau_retrieval=0.3` ở CLI.

| Biến môi trường | Ý nghĩa | Mặc định |
|---|---|---|
| `EVIRAG_HOME` | Thư mục artifact (Drive) | `./artifacts` |
| `EVIRAG_LOCAL_DATA` | Ảnh và `metadata.jsonl` ở đĩa nhanh | `$EVIRAG_HOME/data` |
