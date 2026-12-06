# EviRAG-Vision

Hệ thống RAG đa phương thức có dẫn chứng: tìm ảnh liên quan trong kho 1.500 ảnh (1.200 COCO val2017 + 300 TextVQA có chữ), trích xuất bằng chứng từ từng ảnh (caption, VQA, OCR), rồi trả lời kèm citation dạng `[IMG-01]`. Hệ thống từ chối trả lời khi bằng chứng không đủ hoặc mâu thuẫn.

> Trạng thái: code M0–M8 đã xong (pipeline, 3 gate, bộ câu hỏi, đánh giá, OCR, cross-encoder, ablation), **chưa chạy trên Colab, chưa có số liệu**. Xem [docs/PROGRESS.md](docs/PROGRESS.md).

## Kiến trúc

```
Offline:  COCO 1.200 + TextVQA 300 (seed 42) → BLIP caption + EasyOCR → CLIP embedding → FAISS IndexFlatIP
Online:   câu hỏi → CLIP Top-20 → BLIP-ITM + cross-encoder (caption/OCR) rerank Top-5 → Gate 1 (cosine CLIP thấp)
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
2. **Mở `notebooks/evirag_colab.ipynb` trên Colab** (File → Upload notebook), chọn runtime **T4 GPU**, runtime version **2026.10**. Một notebook duy nhất, các bước bật/tắt bằng cờ ở ô đầu:

| Bước | Cờ | Việc |
|---|---|---|
| 1 | `RUN_DATA` | Tải COCO (~1 GB), chọn 1.200 ảnh, metadata, zip ảnh lên Drive |
| 2 | `RUN_INDEX`, `RUN_OCR` | BLIP caption, EasyOCR, CLIP + FAISS index (resume được) |
| 3 | `RUN_QUESTIONS` | Câu hỏi nháp dev 30 + test 100 (COCO) + 50 câu đọc chữ (TextVQA) |
| 4 | (luôn chạy) | Duyệt câu hỏi **tự động** (`auto_review`): thay câu "How old…", chấp nhận bản nháp, gắn `[auto-approved]` |
| 5 | (luôn chạy) | Nạp pipeline, hỏi thử, bảng bằng chứng, gallery |
| 6 | `RUN_TUNE` | Chọn ngưỡng gate trên **dev** |
| 7 | `RUN_EVAL` | Đánh giá **test**: no-RAG / retrieval-only / full RAG, bảng so sánh |
| 7b | `RUN_ABLATION` | Bonus: tắt lần lượt text rerank / Gate 2 / OCR, bảng `ablation.md` |
| 8 | `LAUNCH_DEMO` | Demo Gradio (link công khai tạm thời) |

Artifact được lưu trên Drive tại `MyDrive/evirag/{data,index,cache,eval,results}`; mỗi bước tự bỏ qua phần đã xong nên mở phiên mới không phải làm lại.

### Chạy toàn bộ không cần sửa cờ: `notebooks/evirag_colab_full.ipynb`

Cùng các bước và cùng thư mục Drive, nhưng không có cờ: chỉ cần **Runtime → Run all**. Mỗi bước tự kiểm tra kết quả đã có trên Drive và chỉ làm phần còn thiếu. Câu hỏi dev/test được duyệt tự động. Ngưỡng chọn trên dev được áp dụng tự động cho test/demo. Cuối cùng gói `results/` + `eval/` thành `MyDrive/evirag/evirag_results.zip` rồi mở demo. Chỉ sinh lại riêng file này: `python scripts/make_notebooks.py evirag_colab_full.ipynb`.

### Chạy trên Kaggle (khi hết GPU Colab)

`notebooks/evirag_kaggle.ipynb` có cùng các bước, chỉ khác ô cài đặt (Kaggle không mount được Drive):

1. Tải thư mục `MyDrive/evirag` về (Drive nén thành zip), tạo **Kaggle Dataset** từ file đó. Nếu code mới hơn bản trong thư mục, tải thêm `dist/evirag-vision.zip` thành một dataset riêng.
2. Kaggle → *New Notebook → File → Import Notebook* → `evirag_kaggle.ipynb`. *Settings*: **GPU T4 x2**, **Internet On**. *Add Input*: các dataset trên.
3. Ô cài đặt tự tìm dataset, chép sang `/kaggle/working/evirag` (ghi được) và cài code. Cờ mặc định: dữ liệu/index/câu hỏi tắt, `RUN_TUNE` bật.
4. Kaggle không tự lưu: trước khi tắt phiên, chạy ô **7c** để tải `evirag_results.zip`, và/hoặc **Save Version**. Phiên sau *Add Input* output của notebook để chạy tiếp (ô cài đặt chọn bản có nhiều file nhất).

Lệnh tương đương (chạy trong thư mục repo trên Colab):
```bash
python -m evirag.data.download --config configs/default.yaml
python -m evirag.data.prepare  --config configs/default.yaml          # hoặc: ... restore
python -m evirag.evidence.caption --config configs/default.yaml
python -m evirag.evidence.ocr --config configs/default.yaml
python -m evirag.retrieval.clip_index build --config configs/default.yaml
python -m evirag.retrieval.clip_index query --config configs/default.yaml --text "a red bus"
python app/gradio_app.py --config configs/default.yaml --share        # link công khai tạm thời

# đánh giá
python -m evirag.eval.questions --config configs/default.yaml         # câu hỏi nháp -> $EVIRAG_HOME/eval/
python -m evirag.eval.review_ui --config configs/default.yaml --split dev --share
python -m evirag.eval.tune      --config configs/default.yaml         # chỉ dùng dev
python -m evirag.eval.run_eval  --config configs/default.yaml --split test --mode all
python -m evirag.eval.report    --split test
python -m evirag.eval.ablation  --config configs/default.yaml         # bonus: text rerank, Gate 2, OCR
```

Quy tắc đánh giá: ngưỡng và prompt chỉ chỉnh trên **dev**; test chỉ chạy sau khi đã chốt ngưỡng trong `configs/default.yaml`. Số liệu báo cáo phải lấy từ file trong `results/`.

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
| `src/evirag/retrieval/` | CLIP + FAISS, BLIP-ITM rerank, cross-encoder text rerank |
| `src/evirag/evidence/` | Caption, VQA, OCR, NLI, bảng bằng chứng, kiểm tra mâu thuẫn |
| `src/evirag/generation/` | Context builder, FLAN-T5, citation, gate từ chối |
| `src/evirag/pipeline.py` | Pipeline online và 2 baseline (`no_rag`, `retrieval_only`) |
| `src/evirag/registry.py` | `ModelRegistry`: nạp model khi cần (lazy), giải phóng, ghi lỗi nạp, đo thời gian nạp và RAM/VRAM |
| `src/evirag/eval/` | Sinh câu hỏi, trang kiểm tra câu hỏi, metric, chọn ngưỡng trên dev, chạy đánh giá, bảng so sánh, ablation |
| `docs/` | Tiến độ, dữ liệu, ghi chú và bản nháp báo cáo (`REPORT.md`) |
| `src/evirag/ui.py`, `app/` | Giao diện Gradio |
| `configs/default.yaml` | Tên model, ngưỡng, đường dẫn |
| `notebooks/` | Notebook Colab có cờ (`evirag_colab.ipynb`), Colab chạy toàn bộ (`evirag_colab_full.ipynb`) và Kaggle (`evirag_kaggle.ipynb`), sinh từ `scripts/make_notebooks.py` |
| `tests/` | Unit test chạy trên CPU |

## Cấu hình

`evirag.config.load_config()` đọc `configs/default.yaml` và kiểm tra kiểu, khoảng giá trị và khóa lạ. Có thể ghi đè từng khóa: `load_config(overrides=["gates.tau_retrieval=0.3"])` hoặc `--set gates.tau_retrieval=0.3` ở CLI.

| Biến môi trường | Ý nghĩa | Mặc định |
|---|---|---|
| `EVIRAG_HOME` | Thư mục artifact (Drive) | `./artifacts` |
| `EVIRAG_LOCAL_DATA` | Ảnh và `metadata.jsonl` ở đĩa nhanh | `$EVIRAG_HOME/data` |

## Đối chiếu yêu cầu đề tài

| Yêu cầu | Ở đâu trong project |
|---|---|
| ≥ 1.000 ảnh, có metadata và nguồn | 1.200 COCO + 300 TextVQA; `metadata.jsonl` có `source_url`, `license` từng ảnh; `results/data_stats.json` ([docs/DATA.md](docs/DATA.md)) |
| Retrieval ảnh theo câu hỏi | CLIP + FAISS Top-20 (`retrieval/clip_index.py`) |
| Rerank | BLIP-ITM (`retrieval/rerank.py`) + cross-encoder trên text evidence (`retrieval/text_rerank.py`, bonus) |
| Trích xuất bằng chứng từ ảnh | Caption BLIP, VQA có mục tiêu, OCR EasyOCR (bonus) → bảng bằng chứng (`evidence/`) |
| Trả lời có trích dẫn | FLAN-T5, citation `[IMG-xx]` kiểm tra bằng NLI, gallery đúng ảnh được trích (`generation/`, `ui.py`) |
| Từ chối khi thiếu bằng chứng | Gate 0 (câu hỏi về thông tin không nhìn thấy được: tên, tuổi, SĐT, chủ sở hữu, nơi/ngày chụp), Gate 1 (cosine CLIP của ảnh truy hồi), Gate 2 (mâu thuẫn, bonus), Gate 3 (citation không được hỗ trợ / `INSUFFICIENT_EVIDENCE`) |
| ≥ 100 câu hỏi: có đáp án / không có đáp án / gây nhiễu | test 100 câu (60/20/20) + dev 30 câu để chọn ngưỡng (`eval/questions.py`, người kiểm tra qua `eval/review_ui.py`) |
| Recall@K, answer correctness, citation accuracy, groundedness, abstention accuracy, latency | `eval/metrics.py` → `results/comparison_test.md` |
| So sánh no-RAG / retrieval-only / full RAG | `eval/run_eval.py --mode all` → `results/comparison_test.md` |
| Giao diện có gallery bằng chứng | Gradio (`ui.py`, `app/gradio_app.py`, bước 8 notebook): gallery ảnh được trích dẫn, tab bằng chứng, tab trace JSON, tab model & bộ nhớ |
| Model registry, lazy loading, cache, device, xử lý lỗi | `registry.py` (`ModelRegistry`, `LazyModel`), cache VQA LRU trong `pipeline.py` (`runtime.vqa_cache_size`), `runtime.device` auto/cuda/cpu, `ModelLoadError` hiển thị trên giao diện, giới hạn `runtime.max_question_chars`, một lượt suy luận đồng thời |
| Latency và memory | `run_eval.py`: nạp trước + warm-up, xóa cache VQA trước mỗi câu, đồng bộ CUDA; RAM/VRAM từng câu và đỉnh GPU mỗi chế độ trong `summary_*.json`; `results/model_registry.json` |
| Bonus: OCR, cross-encoder, contradiction check | `evidence/ocr.py`, `retrieval/text_rerank.py`, `evidence/contradiction.py`; số liệu trước/sau ở `results/ablation.md`, `gate2_effect.json` |
| Báo cáo | [docs/REPORT.md](docs/REPORT.md) (bản nháp, số liệu điền từ `results/`) |
