# Kết quả THẬT trên MM-IMDb (Kaggle 2×T4, 08/12/2026)

44 lần chạy (8 chỉnh + 36 chính), 50 round, 3 seed, embedding CLIP thật. Chỉ số: **micro-F1** (nằm ở cột `acc`).
Siêu tham số chọn trên validation: lr = 0.003, p = 0.3. Bảng: `results/mmimdb/tables/summary.md`.

| Kết luận ở Food-101 | MM-IMDb | Lặp lại? |
|---|---|---|
| Retrain sụt khoảng một nửa ngay sau T0 | ảnh-only 55,0 → 26,3 (N1), → 24,0 (N3) | **Có** |
| AD-mở rộng tốt nhất ở cuối (Full) | N1: 64,2 vs Naive 63,2; N3: 65,2 vs 64,7 | **Có**, chênh nhỏ ở N3 |
| N3: Naive bỏ rơi client chỉ-có-ảnh | ảnh-only cuối 54,8 vs 54,8 | **Không** — chỉ thấy ở Food-101 |
| Dropout có ích khi không ai thiếu (K0) | ảnh-only 50,7 → 54,2 (+3,5) | **Có** |
| Lợi ích dropout mất khi 50% client thiếu (K2) | ảnh-only 53,4 → 55,5 (+2,1) | **Một phần**: lợi ích giảm (3,5 → 2,1) nhưng vẫn dương |
| Phần có ích là dropout, không phải adapter | dropout không adapter tốt nhất K2: Full 66,2, ảnh-only 55,7 | **Có** |

**Cách viết lại cho đúng cả hai bộ dữ liệu:** "lợi ích của dropout nhân tạo GIẢM khi tỉ lệ client thiếu tăng" (không nói "mất hẳn");
hiện tượng Naive bỏ rơi client cũ ở N3 chỉ báo cho Food-101.
