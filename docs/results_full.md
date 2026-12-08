# Kết quả THẬT đầy đủ: P0 + P1 + P2 (Kaggle 2×T4, 08/12/2026)

122 lần chạy (8 chỉnh + 114 chính), embedding CLIP ViT-B/32 thật, 50 round, 3 seed, lr = 0.003, p = 0.5.
Số P0 + P1 trùng khớp tuyệt đối với đợt 1 (`docs/results_P0P1.md`) — kết quả lặp lại được.
Bảng đầy đủ: `results/tables/summary.md`; hình: `results/figures/`.

## Kết luận chính (đọc kèm độ lệch chuẩn qua 3 seed)

1. **AD không thắng FedAvg-0 ở kịch bản chính** (K2: Full 91,3 so với 92,2; ảnh-only 68,4 so với 69,3).
2. **Thành phần có ích là modality dropout, không phải adapter**: dropout không adapter tốt nhất ở K2
   (Full 92,4; ảnh-only 70,7; chữ-only 84,5).
3. **Lợi ích của dropout phụ thuộc vào việc client thiếu bao nhiêu và thiếu gì**:
   - thiếu chữ: +4,6 điểm ảnh-only khi 0% client thiếu (K0), ngang ở 30%, âm ở 50–70%;
   - thiếu ảnh (K4, 50% client): AD tăng ảnh-only 57,2 → 62,4 (+5,2) nhưng giảm nhẹ chữ-only (85,2 → 84,5);
   - non-IID mạnh (α = 0,1, K6): FedAvg-0 tốt hơn ở Full (86,6 so với 85,1); AD làm Gap tăng (23,4 → 28,4).
4. **Prototype completion (PmcmFL-style) không giúp**: ảnh-only 61,3 (FedAvg-0: 69,3), Gap lớn nhất (33,2).
5. **RQ6 – thêm modality giữa chừng**:
   - Retrain luôn làm client chỉ-có-ảnh sụt khoảng một nửa ngay sau T0 (68 → 33–35) ở cả N1, N2, N3.
   - **AD-mở rộng tốt nhất ở cả 3 kịch bản**; lợi thế rõ nhất khi nhiều client nhận chữ (N3): ảnh-only cuối
     68,1 so với Naive 65,3 (+2,8) — Naive để client chỉ-có-ảnh bị bỏ lại, AD-mở rộng thì không.
     Khi ít client nhận chữ (N2): Full 88,4 so với Naive 86,6.
6. **Meta-Adapter (RQ7 rút gọn) không giúp** ở K2 và N1.
7. **Gap client đủ − client thiếu khoảng 22–25 điểm** gần như không đổi theo phương pháp.

## Gợi ý câu chuyện cho bài

"Modality dropout có ích khi nào trong FL thiếu modality" + "thêm modality mới giữa chừng mà không bỏ rơi client cũ".
Đóng góp mạnh nhất là RQ6 (AD-mở rộng giữ client chỉ-có-ảnh ở N3) và quan sát "client thiếu là dropout tự nhiên".
