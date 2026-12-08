# Related work — ghi chú đã kiểm (08/12/2026)

Khóa trích dẫn ở `paper/refs.bib`. Mỗi dòng: bài làm gì → khác nhóm ở đâu.

## FL thiếu modality (tập modality cố định)
- **PmcmFL** `bao2023pmcmfl` (arXiv 2312.13508; code BaoGuangYin/PmcmFL): thư viện prototype theo lớp; prototype làm "mặt nạ" cho modality
  thiếu khi train và khi suy luận đơn modality, thêm số hạng gần dựa trên prototype. Thiếu ngẫu nhiên theo mẫu. → Bản rút gọn của nhóm
  (prototype completion) kém FedAvg-0 ở ảnh-only (61,3 so với 69,3).
- **Fed-PRIME** `phung2025fedprime` (ICCV 2025, tr. 3936–3946; code hangpt01/FedPrime): prompt-tuning trên ViLT, gom và căn chỉnh prompt
  theo mẫu thiếu giữa các client (thuật toán Hungarian); dùng UPMC Food-101. → tập modality cố định.
- **FedMultimodal** `feng2023fedmultimodal`, **CreamFL** `yu2023creamfl`, **CAR-MFL** `poudel2024carmfl` (hai bài sau cần dữ liệu công khai ở server).
- **Repo a-imamshah** `shah2026fmm`: CLIP đóng băng + adapter + dropout; dropout không hơn zero-filling (8 lớp). → nhóm tái lập trên 101 lớp và giải thích khi nào dropout có ích.

## CLIP + adapter trong FL
- **FedCLIP** `lu2023fedclip`: adapter dựa trên attention (AttAI) cho encoder ảnh CLIP đóng băng, chỉ gửi adapter; ảnh đơn modality (PACS…). → không xét đa modality hay thiếu modality.

## Thêm modality theo thời gian (gần nhất với đóng góp chính)
- **Wagner et al.** `wagner2025brainfl` (WACV 2025): một client MỚI mang modality MRI chưa có gia nhập federation đã train; thêm kênh vào lớp đầu,
  khởi tạo từ trọng số một modality cũ; client cũ giữ ổn định. → Nhóm: một PHẦN client đang có nhận thêm modality (20/50/80%), so sánh cách
  khởi tạo + dropout, đo thiệt hại cho client chưa có modality mới (N3: Naive làm họ tụt 68,0 → 65,3, AD-mở rộng giữ 68,1).
- **Tun et al.** `tun2024layerwise` (arXiv 2407.15426): chỉ THẢO LUẬN thêm encoder mới, đóng băng encoder cũ, dùng modality dropout — không có thí nghiệm.
- **FedMChain** `zhang2026fedmchain` (arXiv 2606.01856): train lần lượt từng modality theo pha cho mọi client — lịch train do thiết kế, không phải modality xuất hiện ở một số client.
- **Harmony** `song2025harmony`: học tăng dần theo modality, tập trung (không FL).
- **3FM** `tran2023threefm`: meta-learning cho FL đa modality để thích nghi với modality mới. → Meta-Adapter (bản rút gọn) của nhóm không giúp.

## Kỹ thuật dùng lại
- Modality dropout `neverova2016moddrop`; khởi tạo nhánh mới bằng 0 như LoRA `hu2022lora`; FOMAML/Reptile `finn2017maml`, `nichol2018reptile`.
- FedAvg `mcmahan2017fedavg`, FedProx `li2020fedprox`, CLIP `radford2021clip`, UPMC Food-101 `wang2015upmc`.

## Đã kiểm khác
- **FedTaste** (arXiv 2607.23245): truyền cấu trúc tô-pô cho FL thiếu modality, bài toán truy xuất (retrieval); client thiếu modality chỉ gửi prompt nhẹ. Không trùng; có thể bỏ qua.
- **Số tham số CLIP ViT-B/32**: đếm trực tiếp bằng `transformers` (cấu hình mặc định = ViT-B/32): **151.277.313** (ảnh 87.456.000; chữ 63.165.952).
  So với 421.093 tham số AD: gấp **359 lần**.
