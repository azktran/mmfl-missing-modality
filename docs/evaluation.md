# D3 · Thước đo và cách chấm

Code: `src/mmfl/eval/metrics.py` (có test trong `tests/test_metrics.py`). Mọi số trong bài phải đi qua module này.

## Giao diện model chung

```
logits = model(img, txt, mask)   # img, txt: [B, 512]; mask: [B, 2] = (có ảnh, có chữ)
```

Mọi phương pháp (FedAvg-0, AD, Meta-Adapter, PmcmFL-style) phải nhận đúng ba đối số này để dùng chung hàm chấm.

## Ba kịch bản test, cùng một tập test

| Kịch bản | Ảnh | Chữ | Dùng cho |
|---|---|---|---|
| `full` | có | có | điểm "đủ" |
| `image_only` | có | ẩn | thiếu chữ (kịch bản chính K1–K3, K6–K8) |
| `text_only` | ẩn | có | thiếu ảnh (K4) |

Mask được **ghi đè** lúc chấm, nên một model cho ra cả ba con số trên cùng tập test.

## Thước đo theo từng RQ

| RQ | Thước đo | Hàm | Ghi chú |
|---|---|---|---|
| RQ1 | Accuracy, macro-F1 | `evaluate`, `evaluate_all` | Food-101 cân bằng lớp nên accuracy là số chính, macro-F1 để kiểm tra |
| RQ1 | Drop = Full − Thiếu | `drop` | điểm %, càng nhỏ càng tốt |
| RQ1 | Ret = Thiếu / Full × 100 | `retention` | % giữ lại |
| RQ2 | Byte mỗi round = tham số gửi × 4 × 2 chiều × số client | `comm_bytes_per_round` | đếm từ số tham số, không đo mạng |
| RQ2, RQ6 | Round tới 95% điểm cuối | `rounds_to_threshold` | ngưỡng trong `eval.threshold_frac` |
| RQ2 | Byte tới ngưỡng | `bytes_to_threshold` | |
| RQ5 | Gap = TB client đủ − TB client thiếu | `gap` | trên tập test cục bộ của từng client |
| tất cả | Trung bình ± độ lệch chuẩn mẫu (ddof = 1), 3 seed | `mean_std`, `fmt` | |

## Quy tắc chống "nhìn trộm" tập test

- Tách 10% train làm validation **trước** khi chia cho client (`eval.val_fraction`).
- Chọn siêu tham số (tỉ lệ dropout p, learning rate, μ) **chỉ** trên validation.
- Tập test chỉ chạy một lần cho mỗi cấu hình đã chốt.

## Ra bảng

```
python scripts/make_table.py results/runs.jsonl --scenario K2 --metric acc --out paper/tables/main.tex
```

Định dạng mỗi dòng JSONL và khung bảng xem trong `scripts/make_table.py` và `results/main_table_template.tex`.
