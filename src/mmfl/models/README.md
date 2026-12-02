# models/

Mô hình đa modality (nhiệm vụ I2): encoder ảnh + encoder chữ (pretrained, đóng băng) → fusion → head.
Đầu vào luôn kèm mặt nạ `present[modality]` để mô hình chạy được khi thiếu bất kỳ modality nào.
