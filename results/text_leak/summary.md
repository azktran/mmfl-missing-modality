# Xoá tên món khỏi chữ Food-101 (chạy 18/12/2026)

Notebook `notebooks/kaggle_text_leak.ipynb`, Kaggle 2×T4, phiên bản 1 của notebook `azkhaizio/notebook68cee5a1a0`
(chạy xong trong 1316 giây). Embedding gốc lấy từ Output của `notebook187493d338`, mã băm khớp hoàn toàn với
`results/feats_food101.sha256`. lr = 0.003, p = 0.5 như bài chính. Số dưới đây chép từ log của lần chạy đó;
`runs.jsonl` đầy đủ nằm trong `ket_qua_text_leak.zip` ở tab Output của notebook.

- Trước khi xoá: 76,3% mẫu test chứa tên món; dò tên đoán đúng 75,2%. Sau khi xoá: 0,2%.
- Cosine trung bình giữa embedding chữ mới và cũ: 0,863.

| Kịch bản | Phương pháp | Chỉ số | Chữ gốc (s0 s1 s2 · TB) | Đã xoá tên (s0 s1 s2 · TB) |
|---|---|---|---|---|
| K2 | uni_text | chữ | 84.3 84.1 84.2 · 84.2 | 31.8 31.2 31.7 · 31.6 |
| K2 | uni_image | ảnh | 70.8 70.8 70.9 · 70.9 | 70.8 70.8 70.9 · 70.9 |
| K2 | FedAvg-0 | full | 92.2 92.2 92.3 · 92.2 | 76.0 76.1 76.2 · 76.1 |
| K2 | FedAvg-0 | chỉ ảnh | 69.7 69.2 69.2 · 69.3 | 70.5 70.1 70.1 · 70.2 |
| K2 | FedAvg-0 | chỉ chữ | 82.7 82.8 83.0 · 82.8 | 20.7 20.9 20.7 · 20.7 |
| N3 | Naive | chỉ ảnh | 64.8 65.3 65.7 · 65.3 | 68.3 68.5 68.3 · 68.3 |
| N3 | AD-extend | chỉ ảnh | 68.0 68.3 68.0 · 68.1 | 69.1 68.9 68.8 · 68.9 |
| N3 | Naive | full | 92.3 92.3 92.2 · 92.3 | 75.2 75.0 75.0 · 75.1 |
| N3 | AD-extend | full | 92.7 92.5 92.5 · 92.6 | 76.4 75.6 75.5 · 75.8 |

AD-extend − Naive (chỉ ảnh, N3): chữ gốc +3.20 +2.97 +2.25 (TB +2.81); đã xoá tên +0.84 +0.44 +0.48 (TB +0.59).

Đọc nhanh: bỏ tên món thì chữ từ hơn ảnh 13,3 điểm thành kém ảnh 39,3 điểm (mô hình chỉ chữ 84,2 → 31,6), và
Naive gần như hết bỏ rơi client chỉ có ảnh (65,3 → 68,3). Lợi thế của AD-extend còn +0,6, vẫn cùng dấu cả 3 seed.
Kết quả khớp chiều với thí nghiệm làm yếu chữ S1 (+2,8 → gần 0 khi chữ yếu đi), nhưng cho thấy "độ mạnh" của chữ
trên Food-101 phần lớn đến từ tên món nằm sẵn trong chữ.
