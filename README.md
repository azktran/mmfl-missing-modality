# Robust Multimodal Federated Learning with Missing Modalities

Mã nguồn cho project nghiên cứu: huấn luyện liên kết (federated learning) một mô hình đa modality (ảnh + chữ) khi một phần client bị thiếu modality.

> Trạng thái: đang phát triển. Paper, website và model sẽ được bổ sung link khi phát hành.

## Cấu trúc thư mục

```
configs/            file YAML cho từng thí nghiệm
scripts/            điểm vào: tải dữ liệu, chạy thí nghiệm, vẽ bảng/hình
src/mmfl/
  data/             tải dữ liệu, chia client, mặt nạ thiếu modality
  fl/               khung federated (Flower), hàm gộp phía server
  models/           encoder + fusion + head
  methods/          baseline (FedAvg, FedProx) và phương pháp đề xuất
  utils/            seed, đọc config, logging
tests/              kiểm thử (pytest)
results/            bảng và hình sinh ra (không commit)
```

## Cài đặt

```bash
git clone <repo-url>
cd mmfl-missing-modality
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
pre-commit install
pytest
```

## Chạy thí nghiệm

```bash
python scripts/run_experiment.py --config configs/default.yaml
```

Hướng dẫn tái lập từng bảng trong paper sẽ được bổ sung ở nhiệm vụ I9.

## Đóng góp

Đọc [CONTRIBUTING.md](CONTRIBUTING.md) trước khi tạo nhánh hoặc PR.

## Liên kết

- Paper (arXiv): đang cập nhật
- Website: đang cập nhật
- Dataset split và model (HuggingFace): đang cập nhật

## Trích dẫn

Xem [CITATION.cff](CITATION.cff).
