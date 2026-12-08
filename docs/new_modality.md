# D6 · Kịch bản modality mới (RQ6)

## Kịch bản

| ID | Trước round T0 | Từ round T0 = 25 | Câu hỏi |
|---|---|---|---|
| N1 | mọi client chỉ có ảnh | 50% client có thêm chữ | kịch bản chính |
| N2 | như N1 | 20% client có thêm chữ | ít người có modality mới |
| N3 | như N1 | 80% client có thêm chữ | đa số có modality mới |

Config: `configs/exp/N1–N3.yaml` (`schedule.text_from_round`, `schedule.text_client_rate`, `missing.client_rate: 0`).
Ai nhận chữ được bốc theo seed và ghi vào file split (`text_from_round` của từng client, `null` = không bao giờ có chữ).
Trong vòng lặp FL: `client_modalities(client, round)` trả về (có ảnh, có chữ) đúng theo lịch.

## Ba cách so sánh

| Tên | Làm gì tại T0 | Nhánh chữ khởi tạo | Dropout |
|---|---|---|---|
| **Retrain** | bỏ model cũ, train lại từ đầu với cấu hình mới trong số round còn lại | ngẫu nhiên | không |
| **Naive** | giữ model cũ, bắt đầu cho chữ vào | ngẫu nhiên (adapter chữ init chuẩn) | không |
| **AD-mở rộng** | giữ model cũ, bắt đầu cho chữ vào | adapter chữ gần-đồng-nhất (`near_identity`) | modality dropout p đã chọn ở RQ3 |
| (RQ7) Meta-Adapter | như AD-mở rộng, nhưng adapter được học theo Reptile/FOMAML | gần-đồng-nhất | — |

## Đo gì

- Accuracy `full` và `image_only` ở các round T0−1, T0+1, T0+5, cuối: **có làm hỏng client chỉ-có-ảnh không** (cú sụt ngay sau T0).
- Số round sau T0 để client có chữ đạt 95% điểm cuối (`rounds_to_threshold` trên lịch sử từ T0).
- Gap giữa client có chữ và client không có chữ (`gap`) ở round cuối.
- Tổng byte từ T0 tới ngưỡng (Retrain tốn hơn vì học lại từ đầu).

## Điều phát hiện khi chạy thử (dữ liệu giả, chỉ kiểm tra đường ống)

`benchmark_round.py --config configs/exp/N1.yaml --t0 6 --rounds 12 --n_train 20000` → `results/smoke_N1.json`:
accuracy `text_only` nằm ở mức đoán bừa (khoảng 1%) tới round 5 rồi tăng dần từ round 6, đúng lịch. Đây không phải kết quả.

Một chi tiết thiết kế lộ ra khi đọc code: trước T0, nhánh chữ (adapter chữ và các cột của fusion nhận chữ) **không nhận
gradient nào** vì đầu vào bị nhân 0. Tức là tại T0 nhánh chữ vẫn đúng như lúc khởi tạo. Vì vậy cách khởi tạo nhánh chữ
(ngẫu nhiên hay gần-đồng-nhất) chính là khác biệt then chốt giữa Naive và AD-mở rộng, và nên được nêu rõ trong bài.
