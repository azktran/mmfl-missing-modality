# Kiểm chứng A · Ba vấn đề khi tái lập thí nghiệm

Minh Lê · 16/12/2026 · [Checklist #5](https://github.com/azktran/mmfl-missing-modality/issues/5) · [Phiên bản đã kiểm tra](https://github.com/azktran/mmfl-missing-modality/commit/f33801b15134d873a51247b06526021e4be4edb2)

Các bước dưới đây chạy từ thư mục gốc của repo trên Linux, Python 3.12.16 và PyTorch 2.15.0+cpu. Ba vấn đề ảnh hưởng đến việc cài đặt, đối chiếu và chạy thử. Chưa có bằng chứng cho thấy chúng làm sai kết quả nghiên cứu.

## [#6](https://github.com/azktran/mmfl-missing-modality/issues/6) · Môi trường mới thiếu pytest

**Cách tái hiện.** Trong môi trường Python mới, làm theo [Cách B trong REPRODUCE.md](https://github.com/azktran/mmfl-missing-modality/blob/f33801b/REPRODUCE.md#L27-L29). Cài các gói trong `requirements.txt` và cài dự án bằng `python -m pip install -e .`. Chạy `python -m pytest -q` sẽ gặp `No module named pytest` nếu môi trường chưa có pytest.

**Nguyên nhân và cách xử lý.** Dự án khai báo pytest trong [requirements-dev.txt](../requirements-dev.txt). Sau khi cài riêng pytest, cả 53 bài kiểm thử đều qua trên môi trường mới.

~~~bash
python -m pip install pytest
python -m pytest -q
~~~

## [#7](https://github.com/azktran/mmfl-missing-modality/issues/7) · Tài liệu ghi 52 bài kiểm thử, thực tế có 53

**Cách đối chiếu.** [Dòng 29 của hướng dẫn](https://github.com/azktran/mmfl-missing-modality/blob/f33801b/REPRODUCE.md#L29) ghi `52 passed`. Cùng lệnh kiểm thử ở trên trả về `53 passed` trên cả môi trường đang dùng và môi trường mới sau khi bổ sung pytest.

**Đề xuất.** Ghi rõ 53 bài ở phiên bản đã kiểm tra. Khi bộ test thay đổi, đối chiếu số bài với phiên bản tương ứng và xác nhận tất cả đều qua.

## [#8](https://github.com/azktran/mmfl-missing-modality/issues/8) · Lệnh chạy thử bỏ qua cả 122 cấu hình

**Cách tái hiện.** Trên bản clone mới đã có nhãn Food-101, chạy [lệnh synthetic trong README](https://github.com/azktran/mmfl-missing-modality/blob/f33801b/README.md#L59-L63). Chương trình báo “122 lần chạy trong kế hoạch, 122 đã xong, còn 0”. Như vậy máy vừa kiểm tra chưa thực hiện lượt huấn luyện nào.

**Nguyên nhân.** Git đã lưu sẵn `results/synthetic/runs.jsonl`. Để tiếp tục lần chạy dở, [run_plan.py](https://github.com/azktran/mmfl-missing-modality/blob/f33801b/scripts/run_plan.py#L38-L42) đọc tệp đầu ra và bỏ qua các tổ hợp kịch bản, phương pháp, seed và cấu hình ghi đè đã có kết quả.

**Cách chạy mới.** Tải nhãn thật để sinh embedding giả. Tạo thư mục riêng cho cách chia dữ liệu và kết quả để giữ nguyên tệp mẫu.

~~~bash
python scripts/fetch_upmc_metadata.py --out data/upmc_meta
out=$(mktemp -d) && echo "$out"
python scripts/run_plan.py --synthetic --subsample 0.3 \
  --splits "$out/splits" --set fl.rounds=8 --n_t0 4 \
  --out "$out/runs.jsonl"
~~~

**Dấu hiệu chạy đúng.** Lần mới bắt đầu với 0 lượt đã xong và 122 lượt còn lại. Khi kiểm chứng, chương trình chạy từ 1/122 đến 122/122. Cả 122 dòng khớp kế hoạch, có `synthetic: true` và 8 vòng. Muốn tiếp tục lần chạy dở, dùng lại đường dẫn đã in ra thay vì tạo thư mục mới.

Phép thử này kiểm tra quy trình chạy. Đánh giá độ chính xác của mô hình cần thí nghiệm với embedding thật.
