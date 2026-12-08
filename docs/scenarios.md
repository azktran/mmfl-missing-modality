# Kịch bản thí nghiệm (D1, D6)

Định nghĩa "thiếu": thiếu ở **mức client**. Client bị chọn thiếu modality m thì **mọi mẫu** của client đó
không có m, cả lúc huấn luyện. Tập test của server luôn đủ hai modality (thiếu khi huấn luyện, đủ khi kiểm tra).
Client bị thiếu được chọn ngẫu nhiên theo seed, độc lập với cách chia dữ liệu.

Nguyên tắc: lấy kịch bản gốc K2 rồi mỗi lần chỉ đổi **một** biến.

| ID | Tỉ lệ client thiếu r | Modality thiếu | Chia dữ liệu | Dùng cho |
|---|---|---|---|---|
| K0 | 0% | (không) | Dirichlet α = 0.5 | Mốc trên (Full), RQ1 |
| K1 | 30% | chữ | Dirichlet α = 0.5 | RQ1 |
| **K2** | **50%** | **chữ** | **Dirichlet α = 0.5** | **Kịch bản gốc**: RQ1, RQ2, RQ3, RQ7 |
| K3 | 70% | chữ | Dirichlet α = 0.5 | RQ1 |
| K4 | 50% | ảnh | Dirichlet α = 0.5 | RQ4 |
| K5 | 50% | lẫn lộn | Dirichlet α = 0.5 | RQ4 |
| K6 | 50% | chữ | Dirichlet α = 0.1 | RQ4 |
| K7 | 50% | chữ | Dirichlet α = 1.0 | RQ4 |
| K8 | 50% | chữ | IID | RQ4 (đối chứng) |

Kịch bản modality mới (D6, RQ6): ban đầu mọi client chỉ có ảnh; từ round T0 = 25 (trên tổng 50), một tỉ lệ q
client có thêm chữ.

| ID | q | T0 | Cách so sánh |
|---|---|---|---|
| **N1** | **50%** | 25 | Retrain, Naive, AD-mở rộng |
| N2 | 20% | 25 | như trên (ưu tiên 3) |
| N3 | 80% | 25 | như trên (ưu tiên 3) |

- Retrain: khởi tạo lại tại T0, huấn luyện ảnh + chữ thêm 50 round (so cả tổng round đã dùng).
- Naive: mở phần chữ trong fusion từ T0, FedAvg tiếp, không adapter riêng, không dropout.
- AD-mở rộng: thêm adapter chữ khởi tạo gần đồng nhất (nối tắt), giữ adapter ảnh, tiếp tục với modality dropout.

Cách chạy: `python scripts/run_experiment.py --config configs/exp/K2.yaml --set method.name=adapter`.
