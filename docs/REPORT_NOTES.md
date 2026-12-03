# Ghi chú cho báo cáo

Mọi con số ghi ở đây phải trỏ tới một file trong `results/`.

## Thiết kế (M0)
- Hợp đồng dữ liệu `Evidence` / `RAGResult` tự kiểm tra: citation luôn thuộc evidence, kết quả từ chối luôn có lý do (`low_score`, `contradiction`, `insufficient`, `unsupported`).
- Mọi ngưỡng và tên model nằm trong `configs/default.yaml`. Loader báo lỗi khi có khóa lạ, tránh lỗi gõ sai làm ngưỡng âm thầm rơi về mặc định.
- Các bước tốn thời gian ghi JSONL theo batch và resume được sau khi Colab ngắt phiên.

## Kết quả
(chưa có)
