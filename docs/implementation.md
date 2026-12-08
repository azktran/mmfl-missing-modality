# Phần 3 · Cài đặt (I1–I11)

## Khung FL (I1) — lệch so với kế hoạch

Kế hoạch ghi "Flower". Nhóm dùng **simulator tuần tự tự viết** (`src/mmfl/fl/simulator.py`) vì: embedding CLIP tính sẵn nên
mỗi round chỉ vài giây; Flower kéo theo Ray, chậm hơn nhiều lần ở quy mô này và khó gỡ lỗi. Tính đúng được kiểm bằng test:
FedAvg là trung bình có trọng số theo số mẫu; gộp theo modality bỏ qua adapter client không train; client chỉ thấy chỉ số mẫu của mình.
Nếu reviewer/thầy yêu cầu Flower, có thể chạy đối chứng một kịch bản như repo ở D2 đã làm.

Mỗi round: mọi client tham gia, 1 epoch cục bộ, Adam lr 1e-3 (optimizer mới mỗi round), batch 64; server gộp FedAvg.
Chấm trên toàn bộ tập test sau mỗi round (`eval.every`), ba kịch bản full / image_only / text_only.

## Mô hình (I2)

`AdapterFusion`: [ảnh 512] → adapter dư x + up(ReLU(down x)) (512→64→512), tương tự cho chữ → nhân mask → nối với 2 bit mask
→ Linear 1026→256 + ReLU → head 101 lớp. 421.093 tham số train được (bản không adapter: 288.869).
Adapter khởi tạo gần-đồng-nhất (lớp `up` = 0).

## Phương pháp (I3, I4, I10, I11)

| Tên | Cơ chế |
|---|---|
| fedavg | không adapter, zero-filling, không dropout (FedAvg-0) |
| fedprox | như trên + μ/2‖w − w_global‖², μ = 0.01 |
| local | mỗi client tự train, không gộp; điểm = trung bình các model client |
| centralized | gộp toàn bộ dữ liệu, mọi mẫu đủ modality (cận trên) |
| uni_image / uni_text | chỉ dùng một modality ở cả train và test |
| pmcmfl | **rút gọn** từ PmcmFL: prototype lớp của mỗi modality (gửi 1 lần); lúc train modality thiếu = prototype lớp đúng; lúc chấm = trung bình prototype theo độ giống của modality còn lại (softmax, τ = 0.05) |
| adapter (AD) | adapter + modality dropout p = 0.3 + client không gửi adapter của modality nó không có |
| adapter_p0.1 / p0.5 | chỉnh p (chọn trên validation) |
| adapter_nodrop / adapter_noadapter | ablation RQ3: bỏ dropout / bỏ adapter |
| meta_adapter | **bản rút gọn RQ7**: mỗi batch chia đôi; support = nửa đầu bị ẩn ngẫu nhiên một modality; 1 bước SGD (lr 0.01) trên adapter; loss query (nửa sau, modality thật) tại adapter đã thích nghi; gradient bậc một đưa về adapter gốc (FOMAML) |
| retrain | RQ6: tại T0 bỏ model cũ, train lại từ đầu |
| naive | RQ6: giữ model, adapter chữ khởi tạo ngẫu nhiên, không dropout |
| ad_extend | RQ6: giữ model, adapter chữ gần-đồng-nhất, dropout |

## Điều phát hiện khi chạy thử trên embedding giả (không phải kết quả)

- Trên dữ liệu giả (nhiễu Gauss 512 chiều), **adapter học chậm hơn hẳn** fusion trần, kể cả khi train tập trung
  (65% so với 98% với 12 nghìn mẫu; 92% so với 99,9% với 60 nghìn mẫu): adapter dư dễ khớp nhiễu khi dữ liệu ít.
  Với CLIP thật, repo ở D2 báo adapter + fusion vẫn đạt khoảng 98% (8 lớp). Cần **chỉnh lr cho adapter trên validation**
  trước khi chạy bảng chính; nếu adapter vẫn kém, đó là một kết quả cần báo cáo trung thực.
- Prototype completion đạt gần 100% trên dữ liệu giả vì dữ liệu giả có dạng "tâm lớp + nhiễu", đúng kiểu prototype giỏi nhất.
  Trên dữ liệu thật sẽ không như vậy. Đây là lý do số trên dữ liệu giả không được dùng cho bất kỳ kết luận nào.
