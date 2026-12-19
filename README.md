# Robust Multimodal Federated Learning with Missing Modalities

Mã nguồn cho project nghiên cứu: huấn luyện liên kết (federated learning) một mô hình đa modality (ảnh + chữ) khi một phần client bị thiếu modality.

> Trạng thái: đang phát triển. Paper, website và model sẽ được bổ sung link khi phát hành.

## Cấu trúc thư mục

```
configs/default.yaml      mọi tham số mặc định
configs/exp/K0–K8, N1–N3  12 kịch bản (thiếu modality; modality mới xuất hiện giữa chừng)
scripts/                  fetch_upmc_metadata · extract_embeddings · prepare_data · run_experiment · run_plan
                          make_table · make_figures · benchmark_round · make_run_plan
src/mmfl/
  data/                   nạp embedding, chia client, lịch modality
  fl/simulator.py         mô phỏng FL tuần tự + gộp FedAvg (có bản theo modality)
  models/reference.py     adapter dư + fusion + head; prototype completion; modality dropout
  methods/registry.py     16 phương pháp/biến thể = tổ hợp tuỳ chọn trên cùng simulator
  eval/metrics.py         acc, macro-F1, Drop, Ret, Gap, round/byte tới ngưỡng
  runner.py               config → split → simulator → một dòng JSONL
notebooks/kaggle_full_pipeline.ipynb   chạy toàn bộ trên Kaggle (GPU miễn phí)
docs/                     baselines, evaluation, data_pipeline, compute_budget, new_modality, scenarios
results/                  run_plan.csv, thống kê split, bảng/hình (results/synthetic/ = chạy thử, KHÔNG phải kết quả)
```

## Cài đặt

```bash
git clone https://github.com/azktran/mmfl-missing-modality
cd mmfl-missing-modality
pip install -r requirements.txt && pip install -e .
pytest                      # 52 test, khoảng 20 giây trên CPU
```

## Tái lập toàn bộ kết quả

Hướng dẫn đầy đủ cho 3 đợt chính (214 lần chạy) và 2 thí nghiệm bổ sung ngày 18/12 (21 lần chạy, tổng 235), kể cả cách kiểm tra số có khớp bài không: **[REPRODUCE.md](REPRODUCE.md)**.

Cách nhanh nhất: mở `notebooks/kaggle_full_pipeline.ipynb` trên Kaggle (GPU + Internet + thêm dataset UPMC Food-101), Run All.
Chạy tay từng bước:

```bash
python scripts/fetch_upmc_metadata.py --out data/upmc_meta            # nhãn + chữ (67.972 train / 22.716 test)
python scripts/extract_embeddings.py --images <thư mục images> --meta data/upmc_meta --out feats   # cần GPU
python scripts/prepare_data.py --labels feats/train_y.npy --scenarios configs/exp/*.yaml
python scripts/run_plan.py --feats feats --rq tune --out results/runs.jsonl            # chỉnh lr, p trên validation
python scripts/choose_hparams.py results/runs.jsonl                                   # → CHỌN: train.lr=… method.p_drop=…
python scripts/run_plan.py --feats feats --skip_rq tune --set train.lr=… method.p_drop=… --out results/runs.jsonl
python scripts/make_table.py results/runs.jsonl --outdir results/tables              # summary.md + main.tex
python scripts/make_figures.py results/runs.jsonl --outdir results/figures           # missing_rate, new_modality, alpha, comm
```

Một lần chạy lẻ:

```bash
python scripts/run_experiment.py --feats feats --config configs/exp/K2.yaml --set method.name=adapter seed=0 -v
```

Thử code khi chưa có embedding thật (embedding GIẢ trên nhãn thật, không phải kết quả). Cần nhãn thật trước, và phải
ghi ra **thư mục mới**: `results/synthetic/runs.jsonl` đã có sẵn trong repo, nếu ghi vào đó thì `run_plan.py` coi cả
122 cấu hình là đã xong và không chạy gì (nó tự bỏ qua các lần chạy đã có để chạy tiếp được khi bị ngắt).

```bash
python scripts/fetch_upmc_metadata.py --out data/upmc_meta
python scripts/run_plan.py --synthetic --subsample 0.3 --splits /tmp/thu/splits --set fl.rounds=8 --n_t0 4 \
    --out /tmp/thu/runs.jsonl
```

| Bảng/hình trong bài | Lệnh sinh ra |
|---|---|
| Bảng chính (RQ1, K2) | `make_table.py` → `results/tables/main.tex` |
| Tỉ lệ thiếu, độ lệch dữ liệu, chi phí truyền, RQ6 | `make_table.py` → `summary.md`; `make_figures.py` |
| Hình modality mới (RQ6) | `make_figures.py` → `new_modality.pdf` |

## Đóng góp

Đọc [CONTRIBUTING.md](CONTRIBUTING.md) trước khi tạo nhánh hoặc PR.

## Liên kết

- Paper (arXiv): đang cập nhật
- Website: đang cập nhật
- Dataset split và model (HuggingFace): đang cập nhật

## Trích dẫn

Xem [CITATION.cff](CITATION.cff).
