# So sánh 3 chế độ trên tập `test`

Sinh tự động bởi `python -m evirag.eval.report` từ các file `summary_*.json`.

| mode | n | unverified | R@1 CLIP | R@5 CLIP | R@10 CLIP | R@1 rerank | R@5 rerank | R@10 rerank | EM | token F1 | lenient acc | answer rate | false abstain | cite P | cite R | grounded | abstain acc | abstain P | abstain R | abstain F1 | p50 total ms | p95 total ms | GPU peak MiB | RAM max MiB | GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no-RAG (Suy đoán từ kiến thức mô hình) | 100 | 0 | – | – | – | – | – | – | 0.433 | 0.434 | 0.450 | 1.000 | 0.000 | – | – | – | 0.600 | – | 0.000 | – | 219.990 | 922.370 | 5741.510 | 4596.550 | Tesla T4 |
| retrieval-only (CLIP + caption top-1) | 100 | 0 | – | – | – | – | – | – | 0.000 | 0.003 | 0.017 | 1.000 | 0.000 | 0.183 | 0.183 | 0.000 | 0.600 | – | 0.000 | – | 10.610 | 14.870 | 5681.900 | 4596.830 | Tesla T4 |
| full grounded RAG (Dựa trên bằng chứng) | 100 | 0 | 0.191 | 0.492 | 0.619 | 0.365 | 0.603 | 0.730 | 0.433 | 0.442 | 0.450 | 0.690 | 0.067 | 0.304 | 0.304 | 1.000 | 0.830 | 0.871 | 0.675 | 0.761 | 1090.670 | 1482.500 | 6126.910 | 4634.750 | Tesla T4 |

## Ghi chú
- `no_rag` · signature `b5ea6203cb65` · lý do từ chối: –
- `retrieval_only` · signature `9cb39dece43f` · lý do từ chối: –
- `full_rag` · signature `7a8824df9cac` · lý do từ chối: low_score: 6, contradiction: 8, not_visual: 17

## Định nghĩa
- **R@K CLIP / rerank**: có ít nhất 1 ảnh gold trong Top-K, trước và sau BLIP-ITM rerank (chỉ full_rag ghi thứ hạng).
- **EM / token F1 / lenient acc**: trên câu có đáp án; từ chối tính 0. Lenient = mọi token của một đáp án gold xuất hiện trong câu trả lời.
- **answer rate**: tỷ lệ câu được trả lời; **false abstain**: tỷ lệ câu có đáp án bị từ chối.
- **cite P / R**: ID ảnh được trích dẫn so với `gold_image_ids` (câu có đáp án được trả lời).
- **grounded**: tỷ lệ câu trả lời mà bằng chứng được trích dẫn entail (NLI ≥ ngưỡng). Bổ sung bằng chấm tay ở `grounding_manual_<split>.csv`.
- **abstain**: lớp dương là *từ chối*; so `should_abstain` với kết quả.
- **latency**: p50 / p95 của toàn bộ câu hỏi (ms), sau các lượt warm-up.
- **GPU peak MiB**: đỉnh bộ nhớ tensor CUDA đã cấp phát trong lượt chạy chế độ đó (reset đầu mỗi chế độ; các model đã nạp của chế độ trước vẫn còn trong bộ nhớ). **RAM max MiB**: RSS lớn nhất của tiến trình.
