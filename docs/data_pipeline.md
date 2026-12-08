# D4 · Pipeline dữ liệu

```
ảnh + chữ (UPMC Food-101)
   │  scripts/extract_embeddings.py   ← chạy 1 lần trên Colab/Kaggle (GPU + Internet)
   ▼
feats/{train,test}_{img,txt,y}.npy   (float16, chuẩn hoá L2, [N, 512])
   │  scripts/prepare_data.py --labels feats/train_y.npy --scenarios configs/exp/*.yaml
   ▼
data/splits/<kịch bản>/seed<k>.json  (validation, chỉ số mẫu từng client, modality thiếu, round có chữ)
   │  vòng lặp FL đọc split + client_modalities(client, round)
   ▼
huấn luyện / chấm điểm
```

## Quy tắc

- **Validation tách trước**, phân tầng theo lớp, 10%; client không bao giờ thấy mẫu validation.
- **Cùng seed → cùng cách chia client** cho mọi kịch bản K0–K5 và N1–N3: giữa các kịch bản chỉ khác ai thiếu gì,
  nên chênh lệch kết quả là do thiếu modality, không phải do chia dữ liệu khác.
- Dirichlet α nhỏ có thể sinh client gần rỗng → `dirichlet_with_min_size` bốc lại (tối thiểu 10 mẫu/client);
  số lần bốc lại ghi trong file split (`dirichlet_retries`) để báo cáo.
- File split là thứ được công bố cùng code ("client partitions") để người khác tái lập.

## Thử trên nhãn giả (08/12/2026, trước khi có nhãn thật)

Chưa có dữ liệu thật trong máy chạy, nên chạy `prepare_data.py --synthetic` với 67.988 nhãn ngẫu nhiên đều 101 lớp
(kích thước gần đúng của UPMC Food-101 train, cần kiểm lại). 12 kịch bản × 3 seed sinh trong khoảng 1 giây.
Kết quả ở `results/split_stats_synthetic.csv`. Nhận xét đáng chú ý:

| α | Số lớp ít nhất ở một client | Entropy nhãn TB (tối đa 4,62) |
|---|---|---|
| IID | 101 | 4,61 |
| 1,0 | 98 | 4,25 |
| 0,5 | 86 | 3,96 |
| 0,1 | 42 | 3,18 |

Với 101 lớp và 10 client, α = 0,5 vẫn để mỗi client có ít nhất 86 lớp, tức **lệch nhẹ hơn** nhiều so với các bài dùng
10 lớp. Nếu muốn non-IID "rõ", kịch bản chính có thể cần α = 0,1–0,3. Quyết định này nên chốt lại khi có số liệu thật.

## Việc còn lại

- [ ] Tải UPMC Food-101, kiểm tra thứ tự cột CSV và cấu trúc thư mục ảnh, sửa `COLS` nếu cần.
- [ ] Chạy `extract_embeddings.py` trên Colab (ước tính dưới 1 giờ GPU cho khoảng 90 nghìn cặp), đẩy `feats/` lên HuggingFace.
- [ ] Chạy lại `prepare_data.py` với nhãn thật, ghi bảng thống kê vào phần Setup của bài.

## Cập nhật: nhãn thật (08/12/2026, phần 3)

`scripts/fetch_upmc_metadata.py` lấy danh sách mẫu và chữ của UPMC Food-101 từ repo missing_aware_prompts (giao thức Fed-PRIME dùng).
Gộp val vào train, bỏ mẫu không có chữ: **67.972 train, 22.716 test, 101 lớp, 591–713 mẫu train mỗi lớp**.
File chia client cho 12 kịch bản × 3 seed đã sinh từ nhãn thật: thống kê ở `results/split_stats.csv`.
`extract_embeddings.py` nay đọc thẳng metadata này (ảnh ở `images/{train,test}/<lớp>/<tên>`), đọc ảnh song song,
ảnh hỏng được ghi lại và để vector 0 (giữ nguyên chỉ số mẫu).
