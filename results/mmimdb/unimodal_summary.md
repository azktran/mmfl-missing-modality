# MM-IMDb: mô hình FL chỉ ảnh / chỉ chữ ở K2 (chạy 18/12/2026)

Notebook `notebooks/kaggle_mmimdb_unimodal.ipynb`, Kaggle 2×T4, phiên bản 1 của notebook `azkhaizio/notebook40861be6a9`
(chạy xong trong 3579 giây, trong đó khoảng 57 phút là đọc metadata từ dataset). Embedding lấy từ Output của
`notebookc3947a23cc`. lr = 0.003. Số chép từ log; `runs_unimodal.jsonl` nằm trong `ket_qua_mmimdb_unimodal.zip`.

| Mô hình | s0 | s1 | s2 | TB (micro-F1) |
|---|---|---|---|---|
| uni_image (chỉ ảnh) | 56.5 | 56.0 | 56.2 | 56.2 |
| uni_text (chỉ chữ) | 59.0 | 57.1 | 58.1 | 58.1 |

Chữ − ảnh = +1,8 điểm micro-F1. So sánh cùng cách đo trên Food-101: +13,3 điểm accuracy với chữ gốc (84,2 − 70,9),
và −39,3 điểm khi đã xoá tên món khỏi chữ (31,6 − 70,9; xem `results/text_leak/summary.md`).
