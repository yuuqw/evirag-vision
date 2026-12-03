# Tiến độ EviRAG-Vision

| # | Nội dung | Trạng thái |
|---|---|---|
| M0 | Khung repo, config, schema, test | ✅ Xong trên CPU (2026-12-04) |
| M1 | Tải và chuẩn bị dữ liệu | 🟡 Code xong, test CPU qua. **Chưa chạy trên Colab** |
| M2 | Caption, CLIP, FAISS | 🟡 Code xong. **Chưa chạy trên Colab** |
| M3 | Rerank, VQA, evidence table | 🟡 Code xong. **Chưa chạy trên Colab** |
| M4 | Context, sinh câu trả lời, citation, Gradio | 🟡 Code xong. **Chưa chạy trên Colab** |
| M5 | Gate từ chối, bộ câu hỏi | 🟡 3 gate đã có trong pipeline với ngưỡng tạm. Chưa có bộ câu hỏi, chưa chọn ngưỡng |
| M6 | Đánh giá 3 baseline | ⏳ |
| M7 | OCR, cross-encoder, mâu thuẫn | ⏳ |
| M8 | README, hướng dẫn tái tạo, ghi chú báo cáo | ⏳ |

---

## M0: Khung repo (2026-12-04)

### Đã làm
- `pyproject.toml` (gói `evirag`, layout `src/`), `requirements.txt` cho Colab, `requirements-dev.txt` cho máy cá nhân, `.gitignore`.
- `configs/default.yaml`: đường dẫn, nguồn dữ liệu, 7 model ID, runtime (device, dtype), retrieval (Top-20 → Top-5), generation (512 token), gate, eval.
- `src/evirag/config.py`: nạp YAML thành dataclass bất biến. Báo lỗi khi có khóa lạ, thiếu khóa, sai kiểu hoặc giá trị ngoài khoảng. Hỗ trợ ghi đè `key.path=value` và đọc `EVIRAG_HOME` / `EVIRAG_LOCAL_DATA`.
- `src/evirag/schemas.py`: `ImageRecord` (một dòng `metadata.jsonl`), `Evidence`, `RAGResult`, `EvalQuestion`, `make_cite_id`, `extract_citations`. Mỗi lớp tự kiểm tra hợp lệ khi khởi tạo.
- `src/evirag/jsonl.py`: đọc/ghi JSONL, ghi nối theo batch có `fsync`, `load_done_ids` để resume. Dòng cuối ghi dở (do Colab ngắt) được bỏ qua và cắt đi trước lần ghi tiếp theo.
- Các gói rỗng `data/`, `retrieval/`, `evidence/`, `generation/`, `eval/`. Module bên trong sẽ thêm ở milestone tương ứng.

### Kiểm tra
```
pytest -q   →   61 passed (Windows 11, Python 3.13.5, CPU, không tải model)
```
Chưa chạy trên Colab: M0 không dùng GPU. Cần thử `pip install -r requirements.txt` trên Colab ở đầu M1.

### Quyết định và thay đổi so với CLAUDE.md
- **`RAGResult` thêm 2 trường tùy chọn**: `citation_method` (`"model"` | `"posthoc"` | `None`) để ghi cách gắn citation, và `mode` (`no_rag` | `retrieval_only` | `full_rag`, mặc định `full_rag`) để giao diện gắn nhãn baseline. Các trường gốc giữ nguyên.
- **Ràng buộc trong `RAGResult`**: citation phải thuộc evidence. `answered` thì không có `abstain_reason`. `abstained` bắt buộc có lý do hợp lệ và không được trích dẫn.
- **Loại câu hỏi đánh giá**: `answerable` | `unanswerable` | `distractor`. `answerable` phải có `gold_answers` và `gold_image_ids`. `unanswerable` phải `should_abstain=true`. `distractor` để tự do vì câu gây nhiễu có thể có hoặc không có đáp án.
- **`source_dataset`** nhận `coco_val2017` hoặc `textvqa_val`. `image_id` phải có tiền tố tương ứng (`coco_`, `textvqa_`).
- **Ngưỡng gate trong YAML là giá trị tạm**. Sẽ chọn lại trên tập dev ở M5.
- **`faiss-cpu`** thay vì faiss-gpu: kho chỉ có khoảng 1.500 vector 512 chiều nên tìm kiếm tuyến tính trên CPU là đủ, và gói này dễ cài hơn trên Colab. Độ trễ thật sẽ đo ở M6.
- **Biến môi trường mới `EVIRAG_LOCAL_DATA`**: trỏ tới `/content/data` trên Colab, nơi đọc ảnh nhanh. Nếu không đặt thì dùng `$EVIRAG_HOME/data`.
- Đổi tên `io.py` thành `jsonl.py` để tránh nhầm với module chuẩn `io`.

### Việc người dùng cần làm
1. Xem cấu trúc và chạy `pytest -q`.
2. Tạo repo GitHub `evirag-vision` và cho biết tên người dùng GitHub để điền vào notebook ở M1. Hiện thư mục chưa phải git repo.

---

## M1 → M4 (+ gate của M5): ứng dụng end-to-end (2026-12-04)

Người dùng yêu cầu viết toàn bộ phần ứng dụng trước rồi mới đưa lên Colab chạy, thay vì dừng sau từng milestone.

### Đã làm
| Module | Nội dung |
|---|---|
| `data/download.py` | Tải zip COCO, resume bằng HTTP Range (file `.part`), thử lại khi lỗi mạng |
| `data/prepare.py` | Đọc `captions_val2017.json` trực tiếp trong zip, kiểm tra tên trường, chọn 1.200 ID (`random.Random(42).sample` trên danh sách đã sắp xếp), chỉ giải nén ảnh đã chọn, ghi license `"tên (url)"` theo từng ảnh, caption của người gán ghi riêng (chỉ để đánh giá), zip ảnh đã chọn lên Drive, `data_stats.json` |
| `data/store.py` | `metadata.jsonl` ở Drive (bản gốc) và local; `ensure_local_data` khôi phục ảnh từ zip trên Drive khi mở phiên mới; `ImageStore` có LRU cache |
| `evidence/caption.py` | BLIP caption theo batch, resume qua `cache/captions_blip.jsonl` |
| `retrieval/clip_index.py` | CLIP chuẩn hóa L2, `IndexFlatIP`, `image_ids.json` đúng thứ tự, cache embedding theo batch để resume, CLI `build`/`query` |
| `retrieval/rerank.py` | BLIP-ITM `use_itm_head=True`, softmax, cột 1 ("match") |
| `evidence/vqa.py` | VQA có mục tiêu: hỏi đúng câu hỏi người dùng, câu không phải câu hỏi thì dùng template |
| `evidence/nli.py` | CrossEncoder NLI, thứ tự nhãn đọc từ `config.id2label` |
| `evidence/contradiction.py` | Gate 2: chỉ so trong cùng ảnh (caption/OCR với câu trả lời VQA) hoặc cùng `scene_id` |
| `generation/context.py` | Prompt theo mẫu CLAUDE.md, ngân sách 512 token đếm bằng tokenizer thật, bỏ cả dòng evidence ITM thấp nhất. Text từ caption/OCR được làm sạch (xóa thẻ giống `[IMG-xx]`, ngoặc, xuống dòng) |
| `generation/citation.py` | Kiểm tra citation của model (phải thuộc context **và** được hỗ trợ). Câu thiếu citation được gắn bổ sung (posthoc) theo NLI entailment hoặc khớp từ với câu trả lời VQA. Ghi `citation_method` |
| `generation/abstain.py` | Gate 1 (`low_score`), Gate 3 (`insufficient`, `unsupported`) |
| `pipeline.py` | `full_rag`, `retrieval_only`, `no_rag`. Đo độ trễ từng bước. `trace` ghi lại ứng viên, kết quả gate, prompt, câu trả lời thô |
| `ui.py`, `app/gradio_app.py` | Gradio: câu trả lời kèm nhãn chế độ, gallery đúng ảnh được trích dẫn, bảng bằng chứng, độ trễ |
| `notebooks/01–03` | Sinh từ `scripts/make_notebooks.py`. Lấy code từ zip trên Drive (mặc định) hoặc GitHub |
| `scripts/pack_for_colab.py` | Đóng gói code thành `dist/evirag-vision.zip` để tải lên Drive |

### Kiểm tra trên máy cá nhân (CPU)
- `pytest -q` → **90 passed**: dữ liệu với zip COCO giả, FAISS, pipeline với mô hình giả (cả 3 gate, citation bị bịa, ngân sách token, 3 chế độ).
- **Smoke test API** với Transformers 5.25.1, torch 2.15 CPU, sentence-transformers 6.3, gradio 6.33. Code wrapper thật được chạy với processor/tokenizer thật nhưng model cấu hình tí hon, trọng số ngẫu nhiên. Kết quả: CLIP, ITM, VQA, caption, FLAN-T5 và cả pipeline 3 chế độ chạy thông. Test này **không** nói gì về chất lượng câu trả lời.
- Đã xác nhận: ở Transformers 5.x `CLIPModel.get_image_features` trả về `BaseModelOutputWithPooling` (vector đã chiếu nằm trong `pooler_output`); code xử lý được cả trường hợp này lẫn trường hợp trả tensor như bản cũ.
- Các ô notebook đều compile được sau khi IPython biến đổi magic.
- Colab có thể có phiên bản thư viện khác bản cài ở máy. Cần chạy thật trên Colab để xác nhận.

### Giới hạn đã biết
- Ngưỡng `gates.*` và `evidence.min_itm` là **giá trị tạm**. Câu trả lời có thể từ chối quá nhiều hoặc quá ít cho tới khi chọn ngưỡng trên tập dev (M5).
- TextVQA (`data.include_textvqa`) và OCR thuộc M7, hiện báo `NotImplementedError` nếu bật.
- Chưa có `eval/` (M6) và bộ câu hỏi (M5).

### Việc người dùng cần làm trên Colab
1. Trên máy: `python scripts/pack_for_colab.py` rồi tải `dist/evirag-vision.zip` lên `MyDrive/evirag/`.
2. Chạy lần lượt `01_data` → `02_index` → `03_demo`. Ghi lại lỗi nếu có (kèm phiên bản `torch`/`transformers` in ở ô cài đặt).
3. Sau khi `02_index` chạy thành công: tải `requirements-colab.lock.txt` từ Drive về repo.
