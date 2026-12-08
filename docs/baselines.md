# D2 · Baseline và công trình liên quan

Kiểm tra ngày 08/12/2026 bằng cách clone trực tiếp các repo trên GitHub và đọc README/LICENSE.
Số liệu trích từ repo người khác chỉ để định hướng; trước khi đưa vào bài phải đọc lại bản gốc.

## 1. Baseline nhóm tự chạy (bắt buộc, dùng chung code của nhóm)

| Tên trong bảng | Cách làm | Câu hỏi nó trả lời | Ghi chú cài đặt |
|---|---|---|---|
| **FedAvg-0** | FedAvg, modality thiếu được điền vector 0 (zero-masking) | Mốc chính để so mọi phương pháp | `method.name: fedavg` |
| **FedProx-0** | Như trên + phạt khoảng cách tới model toàn cục, μ ∈ {0.01, 0.1} | Có phải chỉ do non-IID không? | `method.name: fedprox` |
| **Local** | Mỗi client tự train, không chia sẻ | Cận dưới: FL có đáng làm không | chỉ cần tắt bước gộp |
| **Uni-ảnh / Uni-chữ** | FedAvg chỉ trên một modality, mọi client đều có | Đa phương thức có hơn đơn phương thức không | bỏ nhánh còn lại |
| **Centralized** | Gộp toàn bộ dữ liệu, train một chỗ, đủ modality | Cận trên | 1 client |
| **AD (đề xuất)** | Adapter + modality dropout, chỉ gửi adapter/fusion/head | RQ1–RQ3 | `method.name: adapter` |
| **Meta-Adapter** | Reptile/FOMAML trên adapter (RQ7) | RQ7 | sau I11 |

## 2. Baseline "gần đây" lấy từ công trình đã công bố

| Công trình | Nơi đăng | Code | Giấy phép | Dùng thế nào |
|---|---|---|---|---|
| PmcmFL — prototype mask & contrast | TNNLS 2026 (bản AAAI trước đó) | github.com/Noirebao/Multimodal_Federated (repo BaoGuangYin/PmcmFL chỉ trỏ sang đây) | MIT | Cài lại **cơ chế prototype** trên embedding CLIP của nhóm (code gốc dùng BEiT-3 + VQAv2, không chạy thẳng được) |
| CreamFL | ICLR 2023 | github.com/FLAIR-THU/CreamFL | — | Chỉ nhắc trong related work: cần dữ liệu công khai ở server, khác giả định |
| CAR-MFL | MICCAI 2024 | github.com/bhattarailab/CAR-MFL | MIT | Related work (truy xuất dữ liệu công khai để bù modality) |
| FedMultimodal | KDD 2023 ADS | github.com/usc-sail/fed-multimodal | Apache-2.0 | Tham khảo cách mô phỏng missing modality; không dùng làm baseline chính |
| Fed-PRIME | ICCV 2025 (arXiv 2602.07081) | github.com/hangpt01/FedPrime | — | Related work + đối chiếu giao thức dữ liệu (Food-101, MM-IMDb, 20 client, 70% mẫu thiếu) |
| federated-missing-modality (A. I. Shah) | repo, chưa thấy bài báo | github.com/a-imamshah/federated-missing-modality | MIT | **Rủi ro trùng lặp**, xem mục 3 |

Đề xuất chốt: **FedAvg-0, FedProx-0, Local, Uni-ảnh, Uni-chữ, Centralized, PmcmFL-style**. Lý do chọn PmcmFL:
có code mở, giấy phép MIT, cùng bài toán thiếu modality ở mức client, cơ chế (prototype theo lớp) cài lại được trên embedding 512-d trong khoảng 1 ngày.

## 3. Rủi ro novelty phát hiện ở D2 (cần bàn với thầy)

Repo `a-imamshah/federated-missing-modality` (đẩy lên 16/11/2026) dùng **đúng** kiến trúc lõi của nhóm:

- CLIP ViT-B/32 đóng băng, vector 512-d tính sẵn, model nhỏ khoảng 1M tham số, FedAvg;
- một adapter cho mỗi modality + fusion + classifier, modality thiếu được zero-mask;
- modality dropout; "modality-aware averaging": client không gửi adapter mà nó không train được (giảm traffic);
- client cố định kiểu chỉ-ảnh / chỉ-chữ / đủ; UPMC Food-101 (8 lớp) và MM-IMDb; 3 seed; đo traffic và calibration.

Kết quả họ báo cáo (Food-101 8 lớp, 20 client, 3 seed): FedAvg-0 đạt 98.2 / 92.8 (Full / thiếu theo kiểu train),
modality dropout 0.3 đạt 98.1 / 93.1, tức **không hơn FedAvg-0 vượt quá sai số giữa các seed**.

Những gì repo đó **chưa** làm, nên vẫn là phần mới của nhóm:

1. **Modality mới xuất hiện giữa chừng** (RQ6, kịch bản N1–N3): họ không có lịch thêm modality theo round.
2. **Meta-learning trên adapter** (RQ7): không có.
3. **Food-101 đủ 101 lớp** và non-IID Dirichlet trong simulator: họ chỉ dùng 8 lớp (bài toán gần bão hoà, 98%), Dirichlet α=0.1 chỉ chạy trên Flower.
4. Đo **Drop / Ret / Gap** theo client bị thiếu (RQ5).

Đề xuất: (a) trích dẫn repo này và Fed-PRIME trong related work; (b) đưa RQ6 + RQ7 thành đóng góp chính,
RQ1–RQ3 thành phần "tái lập và mở rộng lên 101 lớp"; (c) giả thuyết H1 (dropout thắng zero-filling) phải
được viết ở dạng "kiểm tra", không khẳng định trước.

## 4. Việc còn lại cho người phụ trách

- [ ] Đọc bài PmcmFL (TNNLS 2026) để lấy đúng công thức loss prototype.
- [ ] Kiểm tra FedTaste (arXiv 2607.23245) được repo trên nhắc tới: tìm web ngày 08/12 chưa ra, cần mở thẳng arXiv.
- [ ] Related work về adapter cho CLIP trong FL (không xét thiếu modality): FedCLIP (arXiv 2302.13485), FedENC (IJCAI 2026).
- [ ] Chốt danh sách baseline với thầy trước M2.
