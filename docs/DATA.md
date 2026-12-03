# Dữ liệu

> Điền ở M1, sau khi chạy `prepare` và có số liệu thực tế. Không ghi số trước khi có file.

## Nguồn

| Nguồn | Link | Giấy phép |
|---|---|---|
| COCO val2017 (ảnh) | http://images.cocodataset.org/zips/val2017.zip | Theo từng ảnh (trường `license` trong annotation COCO, Flickr) |
| COCO annotations | http://images.cocodataset.org/annotations/annotations_trainval2017.zip | CC BY 4.0 (annotation) |
| TextVQA v0.5.1 val | https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json | CC BY 4.0 |
| TextVQA ảnh | https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip | CC BY 4.0 |

## Cách chọn ảnh
- (M1) Số ảnh thực tế theo nguồn, seed, file danh sách ID.

## Lưu ý
- Caption COCO do người gán **chỉ dùng để đánh giá**, không đưa vào evidence.
- Trường `caption` trong `metadata.jsonl` do BLIP sinh.
