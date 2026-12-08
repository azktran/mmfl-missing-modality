# ⚠️ Chạy thử bằng embedding GIẢ — KHÔNG phải kết quả nghiên cứu

Mục đích duy nhất: chứng minh toàn bộ code chạy được từ đầu đến cuối (122 dòng kế hoạch, mọi phương pháp,
mọi bảng và hình) trước khi chạy trên embedding CLIP thật ở Kaggle.

- Nhãn: THẬT (UPMC Food-101, lấy ngẫu nhiên 30%: 20.391 train, 6.814 test).
- Embedding: GIẢ (tâm lớp + nhiễu Gauss, `src/mmfl/data/features.py::synthetic_features`).
- 8 round thay vì 50; kịch bản N dùng T0 = 4 thay vì 25.

| File | Nội dung |
|---|---|
| `runs.jsonl`, `run_log.txt` | 116 lần chạy chính (lr mặc định 1e-3) + 8 lần chỉnh trên validation |
| `tables/summary.md`, `tables/main.tex`, `figures/` | bảng/hình sinh tự động từ `runs.jsonl` |
| `runs_tuned.jsonl`, `tables_tuned/` | 21 lần chạy P0 sau khi `choose_hparams.py` chọn lr = 0.003, p = 0.1 |

Không trích bất kỳ con số nào ở đây vào bài, poster hay slide.
