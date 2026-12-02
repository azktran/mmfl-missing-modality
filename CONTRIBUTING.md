# Quy ước làm việc của nhóm

Áp dụng cho cả 5 thành viên. Mục tiêu: 5 người cùng sửa code mà không ghi đè lên nhau, và mọi kết quả trong paper truy ngược được về một lần chạy cụ thể.

## 1. Nhánh (branch)

- `main` luôn chạy được. **Không ai đẩy thẳng lên `main`**; mọi thay đổi đi qua Pull Request (PR).
- Tên nhánh: `<loại>/<mã-nhiệm-vụ>-<mô-tả-ngắn>`, viết thường, nối bằng gạch ngang.
  - `feat/I1-flower-skeleton` (tính năng mới)
  - `fix/D4-dirichlet-seed` (sửa lỗi)
  - `exp/I7-ablation-dropout` (cấu hình hoặc script thí nghiệm)
  - `docs/I9-readme` (tài liệu)
- Mã nhiệm vụ lấy từ Google Sheets lộ trình (S1, R3, D4, I4...).

## 2. Commit

Dạng: `<loại>(<mã>): <mô tả ngắn, thì hiện tại>`

```
feat(I2): add late-fusion head with modality mask
fix(D4): use rng per class in dirichlet split
exp(I6): run fedavg baseline, 3 seeds, alpha=0.5
docs(I9): add reproduction steps to README
```

Loại: `feat`, `fix`, `exp`, `docs`, `refactor`, `test`, `chore`. Mỗi commit làm một việc.

## 3. Pull Request

1. Tạo PR vào `main`, điền đủ mẫu PR (mã nhiệm vụ, đã làm gì, cách kiểm tra).
2. **Cần ít nhất 1 người khác duyệt** trước khi merge. Người duyệt mặc định:
   - Code dữ liệu, khung FL (TV2) → TV3 duyệt
   - Mô hình, phương pháp (TV3) → TV2 duyệt
   - Thí nghiệm, logging (TV4) → TV3 duyệt
   - Tài liệu (TV1, TV5) → bất kỳ ai
3. CI (ruff + pytest) phải xanh.
4. Merge bằng **Squash and merge**, xóa nhánh sau khi merge.
5. PR nhỏ: dưới khoảng 400 dòng thay đổi. PR to quá thì tách.

## 4. Phong cách code

- Python 3.10+, định dạng và kiểm tra bằng `ruff` (đã cấu hình trong `pyproject.toml`). Chạy `pre-commit install` một lần sau khi clone để tự kiểm tra trước mỗi commit.
- Tên hàm, biến: `snake_case`; tên lớp: `PascalCase`; hằng số: `UPPER_CASE`.
- Mỗi hàm công khai có docstring một dòng nói nó làm gì. Comment và docstring viết tiếng Việt hoặc tiếng Anh đều được, nhưng **tên biến, hàm và thông điệp commit dùng tiếng Anh**.
- Có type hint cho tham số và giá trị trả về.
- Code dùng lại đặt trong `src/mmfl/`; script chạy đặt trong `scripts/`. Notebook chỉ để khám phá, không để logic chính trong notebook.

## 5. Thí nghiệm và tái lập

- **Không sửa tham số cứng trong code.** Mọi tham số nằm trong file YAML ở `configs/`. Thí nghiệm mới thì tạo file config mới, ví dụ `configs/exp/alpha05_missing50_text.yaml`.
- Mỗi lần chạy phải ghi lại: file config, seed, mã commit (`git rev-parse HEAD`). Log lên W&B hoặc TensorBoard.
- Mỗi cấu hình chạy 3 seed (42, 43, 44), báo cáo trung bình ± độ lệch chuẩn.
- Tập test chỉ dùng để báo cáo cuối. Chọn siêu tham số dựa trên validation.
- Chuẩn hóa, chọn đặc trưng... chỉ tính trên phần train (tránh rò rỉ dữ liệu).

## 6. Dữ liệu và file nặng

- **Không đẩy dữ liệu, checkpoint, log lên GitHub** (đã chặn trong `.gitignore`, pre-commit chặn file trên 1 MB).
- Dữ liệu tải bằng script trong `scripts/`; chỉ số chia client và model cuối cùng đưa lên HuggingFace (nhiệm vụ P1).

## 7. Issue

- Mỗi nhiệm vụ trong lộ trình có thể mở một issue với mã nhiệm vụ ở đầu tiêu đề, ví dụ `[I4] Adapter cho từng modality`.
- Lỗi thì dùng mẫu "Báo lỗi"; ghi rõ config, seed, lệnh đã chạy và thông báo lỗi.
