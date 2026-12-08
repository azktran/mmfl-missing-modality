# D5 · Kế hoạch chạy và ngân sách tính toán

## Đo được gì (08/12/2026)

`scripts/benchmark_round.py`, 3–5 round FedAvg + modality dropout trên dữ liệu GIẢ có kích thước thật
(67.988 mẫu train, 101 lớp, 10 client, 1 epoch cục bộ, batch 64, Adam), máy 2 luồng CPU, không GPU, torch 2.15:

| Số đo | Giá trị |
|---|---|
| Thời gian một round (trung vị) | khoảng 3,2 giây (round đầu khoảng 4 giây do khởi động) |
| Tham số train được (adapter ảnh + adapter chữ + fusion + head) | 421.093 |
| Byte mỗi round nếu gửi toàn bộ tham số train được (lên + xuống, 10 client) | khoảng 33,7 MB |

Kết quả thô: `results/benchmark_cpu.json`. Accuracy trong file đó là trên dữ liệu giả, **không phải kết quả**.

## Ước tính (chưa phải số đo)

- Một lần chạy 50 round: khoảng 3 phút CPU. Hệ số cho phương pháp chưa có code (Meta-Adapter × 2, PmcmFL × 1,3) là giả định.
- Kế hoạch `results/run_plan.csv`: 116 lần chạy.

| Ưu tiên | Nội dung | Số lần chạy | Ước tính CPU |
|---|---|---|---|
| P0 | Bảng chính K2 (7 phương pháp × 3 seed) + 2 lần chỉnh p | 23 | khoảng 1 giờ |
| P1 | Quét tỉ lệ thiếu K0/K1/K3, ablation RQ3, RQ6 trên N1, RQ7 | 39 | khoảng 2 giờ |
| P2 | RQ4 (K4–K8), RQ6 trên N2/N3, PmcmFL | 54 | khoảng 2,4 giờ |
| | **Tổng** | **116** | **khoảng 5,4 giờ** |

- RQ2 (chi phí truyền) **không cần chạy thêm**: byte tính từ số tham số; số round tới ngưỡng lấy từ các lần chạy P0/P1.
  Để so sánh: fine-tune toàn bộ CLIP ViT-B/32 (khoảng 151 triệu tham số) phải gửi khoảng 600 MB mỗi client mỗi chiều,
  so với khoảng 1,7 MB của thiết kế adapter (cần kiểm lại số tham số CLIP chính xác khi viết bài).

## Kết luận cho nhóm

1. **Tính toán không phải nút thắt.** Toàn bộ 116 lần chạy vừa trong một buổi tối trên laptop; chia 5 người thì mỗi người
   dưới 1,5 giờ máy. Không cần thuê GPU cho phần FL.
2. **Nút thắt thật là bước trích embedding CLIP** (cần GPU + Internet, một lần). Làm sớm nhất có thể trên Colab/Kaggle.
3. Vì rẻ, có thể tăng lên 5 seed cho bảng chính nếu chênh lệch giữa các phương pháp nhỏ (như repo ở D2 gặp).

## Việc còn lại

- [ ] Đo lại `benchmark_round.py` trên máy của từng thành viên, cập nhật `sec_per_round_median`, chạy lại `make_run_plan.py`.
- [ ] Đo hệ số thật cho Meta-Adapter khi I11 xong.
- [ ] Phân công P0 cho 1 người chạy liền mạch (tránh lệch phiên bản code giữa các máy).
