# Ablation các phần mở rộng (bonus)

Sinh tự động bởi `python -m evirag.eval.ablation` từ `summary_*__<variant>.json`. Mỗi dòng chỉ đổi **một** công tắc so với `full`; cùng model, cùng ngưỡng (đã chốt trên dev).

| split | variant | n | R@1 rerank | R@5 rerank | lenient acc | lenient acc (answered) | answer rate | false abstain | abstain acc | abstain F1 | cite P | grounded | contradiction abstains | p50 total ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | full RAG (mọi phần mở rộng bật) | 100 | 0.365 | 0.603 | 0.450 | 0.482 | 0.690 | 0.067 | 0.830 | 0.761 | 0.304 | 1.000 | 8 | 1090.670 |
| test | bỏ cross-encoder text rerank | 100 | 0.397 | 0.651 | 0.467 | 0.491 | 0.720 | 0.050 | 0.820 | 0.735 | 0.368 | 1.000 | 5 | 1072.950 |
| test | bỏ Gate 2 (kiểm tra mâu thuẫn) | 100 | 0.365 | 0.603 | 0.450 | 0.474 | 0.760 | 0.050 | 0.780 | 0.656 | 0.298 | 1.000 | 0 | 1091.140 |
| test | bỏ Gate 0 (câu hỏi không nhìn thấy được) | 100 | 0.350 | 0.562 | 0.450 | 0.482 | 0.810 | 0.067 | 0.710 | 0.508 | 0.304 | 1.000 | 12 | 1093.700 |
| ocr | có OCR (ảnh gold cho sẵn) | 50 | 1.000 | 1.000 | 0.260 | 0.382 | 0.680 | 0.320 | 0.680 | – | 1.000 | 1.000 | 15 | 647.590 |
| ocr | không OCR (ảnh gold cho sẵn) | 50 | 1.000 | 1.000 | 0.260 | 0.394 | 0.660 | 0.340 | 0.660 | – | 1.000 | 1.000 | 16 | 525.030 |

## Gate 2 trước / sau

- Gate 2 chặn **8** câu ở cấu hình `full` (6 trong số đó là câu lẽ ra phải từ chối).
- Khi tắt Gate 2, các câu đó: đúng 0, sai 7, vẫn bị từ chối ở gate khác 1.
- Chi tiết từng câu: `gate2_effect.json`. Gate 2 có ích khi số câu *sai* lớn hơn số câu *đúng*.

## Gate 0 trước / sau (theo loại câu)

Gate 0 từ chối câu hỏi về thông tin ảnh không thể có (tên, tuổi, số điện thoại, chủ sở hữu, nơi/ngày chụp) trước khi chạy mô hình. Câu *không có đáp án* của bộ test được sinh từ chính các loại thông tin này, nên tỷ lệ từ chối của loại câu đó khi bật Gate 0 là **lạc quan**.

| loại câu | n | answer rate (full) | answer rate (bỏ Gate 0) | đúng (full) | đúng (bỏ Gate 0) | lý do từ chối (full) |
|---|---|---|---|---|---|---|
| answerable | 60 | 0.933 | 0.933 | 0.450 | 0.450 | {'low_score': 2, 'contradiction': 2} |
| distractor | 20 | 0.600 | 0.600 | – | – | {'contradiction': 4, 'low_score': 4} |
| unanswerable | 20 | 0.050 | 0.650 | – | – | {'not_visual': 17, 'contradiction': 2} |

## Ghi chú
- `ocr_*`: câu hỏi đọc chữ của TextVQA (đáp án do 10 người gán, lấy đáp án ≥ 3/10). Các câu này không chỉ rõ ảnh nào nên chạy với **ảnh gold cho sẵn**; chúng đo phần *đọc*, không đo retrieval.
- Trọng số text rerank (`retrieval.text_rerank_weight`) cố định từ trước, không chỉnh theo bảng này.
- Câu chưa được người kiểm tra trong các lần chạy: 0.
