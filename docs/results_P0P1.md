# Kết quả THẬT đợt 1: P0 + P1 (Kaggle, 08/12/2026)

Chạy trên Kaggle (2 × T4), embedding CLIP ViT-B/32 thật của toàn bộ UPMC Food-101 (67.972 train / 22.716 test, 0 ảnh hỏng),
50 round, 3 seed. Siêu tham số chọn trên validation: **lr = 0.003, p = 0.5** (`results/chosen_hparams.txt`).
68 lần chạy: 8 chỉnh + 60 chính. Bảng đầy đủ: `results/tables/summary.md`; hình: `results/figures/`. P2 chưa chạy.

## Những gì số liệu nói (đọc kèm độ lệch chuẩn, 3 seed)

1. **AD (adapter + dropout) không thắng FedAvg-0 ở kịch bản chính K2**: Full 91,3 so với 92,2; ảnh-only 68,4 so với 69,3.
   Khớp với cảnh báo ở D2.
2. **Ablation chỉ ra phần có ích là dropout, không phải adapter**: bỏ adapter, giữ dropout (`adapter_noadapter`) là tốt nhất
   ở K2: Full 92,4 ± 0,0; ảnh-only 70,7 ± 0,1 (FedAvg-0: 69,3 ± 0,3); chữ-only 84,5 (82,8). Bỏ dropout, giữ adapter thì tệ hơn.
3. **Lợi ích của dropout giảm dần khi nhiều client bị thiếu** (hình `missing_rate`): khi không client nào thiếu (K0),
   AD tăng ảnh-only từ 62,9 lên 67,5 (+4,6); ở 30% thiếu thì ngang nhau; ở 50–70% FedAvg-0 nhỉnh hơn.
   Cách hiểu: client thiếu chữ tự nó đã là "dropout tự nhiên" cho model chung. Đây là phát hiện đáng viết thành một mục.
4. **Gap giữa client đủ và client thiếu khoảng 22–24 điểm cho mọi phương pháp**: không phương pháp nào thu hẹp được.
5. **Meta-Adapter (bản rút gọn RQ7) không giúp**: kém AD khoảng 1–2 điểm ở cả K2 và N1.
6. **RQ6 (N1, chữ xuất hiện ở round 25)**: Retrain làm client chỉ-có-ảnh sụt từ 68,0 xuống 33,0 ngay sau T0;
   Naive và AD-mở rộng giữ nguyên (67,4 và 67,8). AD-mở rộng cao nhất ở cuối (Full 91,9 ± 0,0; ảnh-only 68,3 ± 0,1)
   nhưng chênh với Naive nhỏ (91,5 / 67,3). Cả hai đạt 95% sau khoảng 3 round, Retrain khoảng 6.
7. **Chi phí truyền**: AD gửi nhiều hơn FedAvg-0 (421 nghìn so với 289 nghìn tham số; 32,4 so với 23,1 MB/round)
   vì có thêm adapter. Câu chuyện "chỉ gửi adapter nên rẻ" chỉ đúng khi so với fine-tune cả CLIP (khoảng 151 triệu tham số).

## Lưu ý khi viết

- p = 0.5 được chọn ở lr = 1e-3 (dòng chỉnh p chạy ở lr mặc định), sau đó dùng với lr = 3e-3. Nên ghi rõ.
- "Round tới 95%" của Centralized = 1 không có nghĩa so sánh (mỗi "round" là một epoch trên toàn bộ dữ liệu).
